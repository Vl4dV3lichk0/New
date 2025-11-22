import sys
import os
import queue
import time
import threading
import datetime
import numpy as np
import sounddevice as sd

# CRITICAL FIX for Windows [WinError 1314]
# Disable symlinks completely - forces copy instead
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'
import torch
import noisereduce as nr
from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                              QWidget, QLabel, QPushButton, QListWidget, QListWidgetItem,
                              QTabWidget, QLineEdit, QScrollArea, QGridLayout, QFrame,
                              QSplitter, QTextEdit, QDialog, QDialogButtonBox, QMessageBox,
                              QInputDialog, QGraphicsOpacityEffect)
from PyQt6.QtCore import QTimer, Qt, pyqtSignal, QObject, QThread, QPropertyAnimation, QEasingCurve, QPoint
from PyQt6.QtGui import QFont, QColor
import pyqtgraph as pg

# Try to import SpeakerIdentifier
try:
    from speaker_id import SpeakerIdentifier
    HAS_SPEAKER_ID = True
except ImportError:
    print("SpeakerIdentifier not found or dependencies missing.")
    HAS_SPEAKER_ID = False

# Configuration
SAMPLE_RATE = 16000
CHUNK_SIZE = 512
HISTORY_SIZE = SAMPLE_RATE * 5
MIN_SPEECH_DURATION = 1.0

class AudioCapture:
    def __init__(self, sample_rate=SAMPLE_RATE, chunk_size=CHUNK_SIZE):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.queue = queue.Queue()
        self.running = False
        self.stream = None
        self.dummy_thread = None

    def start(self):
        self.running = True
        try:
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.chunk_size,
                callback=self._callback
            )
            self.stream.start()
            print("Audio capture started successfully.")
        except Exception as e:
            print(f"Error starting audio capture: {e}")
            print("Falling back to dummy audio mode.")
            self.stream = None
            self.dummy_thread = threading.Thread(target=self._dummy_generator)
            self.dummy_thread.daemon = True
            self.dummy_thread.start()

    def stop(self):
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
        if self.dummy_thread:
            self.dummy_thread.join(timeout=1.0)

    def _callback(self, indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        if self.running:
            self.queue.put(indata.copy())

    def _dummy_generator(self):
        while self.running:
            time.sleep(self.chunk_size / self.sample_rate)
            noise = np.random.normal(0, 0.01, (self.chunk_size, 1)).astype(np.float32)
            self.queue.put(noise)

class VADWrapper:
    def __init__(self):
        print("Loading Silero VAD...")
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        hub_dir = os.path.join(base_dir, "pretrained_models", "torch_hub")
        repo_dir = os.path.join(hub_dir, "snakers4_silero-vad_master")
        
        # Ensure repo is downloaded
        if not os.path.exists(repo_dir):
            os.makedirs(hub_dir, exist_ok=True)
            torch.hub.set_dir(hub_dir)
            try:
                # This might fail at the model loading stage, but will download the repo
                torch.hub.load(repo_or_dir='snakers4/silero-vad',
                             model='silero_vad',
                             force_reload=False,
                             trust_repo=True)
            except RuntimeError:
                pass # Expected failure on Windows with Cyrillic paths
            except Exception as e:
                print(f"Warning during VAD download: {e}")

        # Add src to sys.path to import utils
        src_dir = os.path.join(repo_dir, "src")
        if src_dir not in sys.path:
            sys.path.append(src_dir)
            
        try:
            from silero_vad import utils_vad
            
            # Load model manually using file object to handle Cyrillic paths
            model_path = os.path.join(src_dir, "silero_vad", "data", "silero_vad.jit")
            with open(model_path, 'rb') as f:
                self.model = torch.jit.load(f)
            self.model.eval()
            
            # Bind utils
            self.get_speech_timestamps = utils_vad.get_speech_timestamps
            self.save_audio = utils_vad.save_audio
            self.read_audio = utils_vad.read_audio
            self.VADIterator = utils_vad.VADIterator
            self.collect_chunks = utils_vad.collect_chunks
            
            print("Silero VAD loaded successfully (manual mode).")
            
        except Exception as e:
            print(f"Critical Error loading VAD: {e}")
            # Fallback to dummy model if everything fails
            self.model = lambda x, y: torch.tensor([[0.0]])
            self.get_speech_timestamps = lambda x, y, z: []

    def process(self, audio_chunk):
        tensor = torch.from_numpy(audio_chunk).float()
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        try:
            speech_prob = self.model(tensor, SAMPLE_RATE).item()
        except:
            speech_prob = 0.0
        return speech_prob

class IdentificationWorker(QThread):
    """Async worker for speaker identification to prevent UI freeze"""
    finished = pyqtSignal(dict)
    
    def __init__(self, speaker_id, audio_data):
        super().__init__()
        self.speaker_id = speaker_id
        self.audio_data = audio_data
    
    def run(self):
        try:
            result = self.speaker_id.identify(self.audio_data)
            self.finished.emit(result)
        except Exception as e:
            self.finished.emit({"status": "error", "msg": str(e)})

class VoicePrintApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VoicePrint ID v0.2 - Real-time Speaker Identification")
        self.resize(1400, 800)

        # Components
        self.audio_capture = AudioCapture()
        self.vad = VADWrapper()
        self.noise_profile = None
        self.is_calibrating = False
        self.calibration_buffer = []
        
        # Speaker ID
        self.speaker_id = None
        if HAS_SPEAKER_ID:
            print("Initializing Speaker Identifier...")
            try:
                # Use local database path
                base_dir = os.path.dirname(os.path.abspath(__file__))
                db_path = os.path.join(base_dir, "voiceprint.db")
                self.speaker_id = SpeakerIdentifier(db_path=db_path)
                print("Speaker Identifier Ready.")
            except Exception as e:
                print(f"Failed to init SpeakerIdentifier: {e}")

        # Speech Accumulation
        self.speech_buffer = []
        self.is_speaking = False
        self.silence_counter = 0
        
        # Event History
        self.event_history = []
        
        # Worker for async identification
        self.identification_worker = None

        # Setup UI
        self.setup_ui()
        
        # Apply dark theme styling
        self.apply_dark_theme()
        
        # Start Audio
        self.audio_capture.start()
        self.timer.start()
        
        # Load profiles
        if self.speaker_id:
            self.refresh_profiles()

    def apply_dark_theme(self):
        """Apply beautiful dark theme with high contrast and no borders"""
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #1a1a2e, stop:1 #16213e);
            }
            QWidget {
                color: #e0e0e0;
                background: transparent;
            }
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4CAF50, stop:1 #45a049);
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 10px;
                font-size: 13px;
                font-weight: bold;
                min-height: 18px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5fbf63, stop:1 #4CAF50);
            }
            QPushButton:pressed {
                background: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #3a3a4a;
                color: #7a7a8a;
            }
            QListWidget {
                border: none;
                border-radius: 14px;
                background-color: rgba(30, 30, 47, 0.8);
                padding: 10px;
                outline: none;
            }
            QListWidget::item {
                padding: 14px;
                border-radius: 10px;
                margin: 4px;
                color: #e0e0e0;
                background-color: transparent;
            }
            QListWidget::item:selected {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #2196F3, stop:1 #1976d2);
                color: white;
            }
            QListWidget::item:hover {
                background-color: rgba(42, 42, 62, 0.8);
            }
            QTextEdit {
                border: none;
                border-radius: 14px;
                background-color: rgba(30, 30, 47, 0.8);
                padding: 14px;
                color: #e0e0e0;
                selection-background-color: #2196F3;
            }
            QTab Widget::pane {
                border: none;
                border-radius: 14px;
                background-color: rgba(30, 30, 47, 0.6);
                padding: 8px;
            }
            QTabBar::tab {
                background-color: rgba(42, 42, 62, 0.6);
                color: #a0a0b0;
                padding: 12px 26px;
                margin-right: 5px;
                border-top-left-radius: 12px;
                border-top-right-radius: 12px;
                border: none;
            }
            QTabBar::tab:selected {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2196F3, stop:1 #1976d2);
                color: white;
                font-weight: bold;
            }
            QTabBar::tab:hover:!selected {
                background-color: rgba(58, 58, 78, 0.8);
                color: #e0e0e0;
            }
            QLabel {
                color: #e0e0e0;
                background: transparent;
            }
            QSplitter::handle {
                background-color: transparent;
            }
        """)

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Left Panel
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Header
        header_layout = QHBoxLayout()
        self.status_label = QLabel("Status: Ready")
        self.status_label.setFont(QFont("Arial", 11))
        self.status_label.setStyleSheet("color: #a0d0b0; font-weight: 500;")
        
        self.vad_indicator = QLabel("● Silence")
        self.vad_indicator.setFont(QFont("Arial", 11, QFont.Weight.Bold))
        self.vad_indicator.setStyleSheet("""
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #555568, stop:1 #6a6a7e);
            color: white;
            padding: 10px 20px;
            border-radius: 18px;
            border: none;
        """)
        self.vad_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.vad_opacity = QGraphicsOpacityEffect()
        self.vad_opacity.setOpacity(1.0)
        self.vad_indicator.setGraphicsEffect(self.vad_opacity)
        
        self.calibrate_btn = QPushButton("🎙️ Calibrate Noise")
        self.calibrate_btn.clicked.connect(self.start_calibration)
        
        header_layout.addWidget(self.status_label)
        header_layout.addWidget(self.calibrate_btn)
        header_layout.addStretch()
        header_layout.addWidget(self.vad_indicator)
        left_layout.addLayout(header_layout)
        
        # Speaker Card
        speaker_card = QFrame()
        speaker_card.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba(42, 42, 62, 0.9), stop:1 rgba(30, 30, 47, 0.9));
                border-radius: 18px;
                padding: 25px;
                border: none;
            }
        """)
        speaker_card_layout = QVBoxLayout(speaker_card)
        
        self.speaker_label = QLabel("🎧 Listening...")
        self.speaker_label.setFont(QFont("Arial", 26, QFont.Weight.Bold))
        self.speaker_label.setStyleSheet("color: #ffffff; background: transparent;")
        
        self.speaker_opacity = QGraphicsOpacityEffect()
        self.speaker_opacity.setOpacity(1.0)
        self.speaker_label.setGraphicsEffect(self.speaker_opacity)
        
        self.confidence_label = QLabel("")
        self.confidence_label.setFont(QFont("Arial", 15))
        self.confidence_label.setStyleSheet("color: #b5b5d0; background: transparent;")
        
        speaker_card_layout.addWidget(self.speaker_label)
        speaker_card_layout.addWidget(self.confidence_label)
        left_layout.addWidget(speaker_card)
        
        # Waveform
        self.plot_widget = pg.PlotWidget(title="<span style='color: #e0e0e0; font-size: 15pt; font-weight: bold;'>Real-time Audio Waveform</span>")
        self.plot_widget.setYRange(-1, 1)
        self.plot_widget.setBackground('#1e1e2f')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.12)
        
        gradient = pg.mkPen(color='#00e5ff', width=3)
        self.plot_curve = self.plot_widget.plot(pen=gradient)
        self.plot_curve.setDownsampling(auto=True, method='mean')
        
        left_layout.addWidget(self.plot_widget)
        self.audio_buffer = np.zeros(HISTORY_SIZE)
        
        # Right Panel
        right_panel = QTabWidget()
        
        # Profiles Tab
        profiles_tab = QWidget()
        profiles_layout = QVBoxLayout(profiles_tab)
        profiles_layout.setContentsMargins(12, 12, 12, 12)
        
        profiles_header = QLabel("👥 Speaker Profiles")
        profiles_header.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        profiles_header.setStyleSheet("color: #ffffff; padding: 10px; background: transparent;")
        profiles_layout.addWidget(profiles_header)
        
        self.profiles_list = QListWidget()
        self.profiles_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.profiles_list.setStyleSheet("font-size: 14px; font-weight: 500;")
        self.profiles_list.itemDoubleClicked.connect(self.rename_profile_dialog)
        profiles_layout.addWidget(self.profiles_list)
        
        # Buttons
        profile_buttons = QHBoxLayout()
        
        #refresh_btn = QPushButton("🔄 Refresh")
        #refresh_btn.clicked.connect(self.refresh_profiles)
        #profile_buttons.addWidget(refresh_btn)
        
        rename_btn = QPushButton("✏️ Rename")
        rename_btn.clicked.connect(self.rename_profile_dialog)
        profile_buttons.addWidget(rename_btn)
        
        merge_btn = QPushButton("🔗 Merge")
        merge_btn.setStyleSheet("QPushButton { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2196F3, stop:1 #1976d2); }")
        merge_btn.clicked.connect(self.merge_profiles_dialog)
        profile_buttons.addWidget(merge_btn)
        
        delete_btn = QPushButton("🗑️ Delete")
        delete_btn.setStyleSheet("QPushButton { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #f44336, stop:1 #d32f2f); }")
        delete_btn.clicked.connect(self.delete_profile_dialog)
        profile_buttons.addWidget(delete_btn)
        
        profiles_layout.addLayout(profile_buttons)
        right_panel.addTab(profiles_tab, "📋 Profiles")
        
        # History Tab
        history_tab = QWidget()
        history_layout = QVBoxLayout(history_tab)
        history_layout.setContentsMargins(12, 12, 12, 12)
        
        history_header = QLabel("📊 Event History")
        history_header.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        history_header.setStyleSheet("color: #ffffff; padding: 10px; background: transparent;")
        history_layout.addWidget(history_header)
        
        self.history_list = QTextEdit()
        self.history_list.setReadOnly(True)
        self.history_list.setStyleSheet("font-family: 'Consolas', monospace; font-size: 13px; line-height: 1.5;")
        history_layout.addWidget(self.history_list)
        
        clear_history_btn = QPushButton("🗑️ Clear History")
        clear_history_btn.setStyleSheet("QPushButton { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #9e9e9e, stop:1 #757575); }")
        clear_history_btn.clicked.connect(self.clear_history)
        history_layout.addWidget(clear_history_btn)
        
        right_panel.addTab(history_tab, "📜 History")
        
        # Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setStyleSheet("QSplitter::handle { background-color: transparent; width: 3px; }")
        
        main_layout.addWidget(splitter)
        
        # Timer
        self.timer = QTimer()
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.update_loop)

    def animate_vad_indicator(self, is_speech):
        """Smooth VAD indicator transition"""
        if is_speech:
            new_style = """
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4CAF50, stop:1 #45a049);
                color: white;
                padding: 10px 20px;
                border-radius: 18px;
                border: none;
            """
            new_text = "● SPEECH"
        else:
            new_style = """
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #555568, stop:1 #6a6a7e);
                color: white;
                padding: 10px 20px;
                border-radius: 18px;
                border: none;
            """
            new_text = "● Silence"
        
        if self.vad_indicator.text() != new_text:
            self.vad_indicator.setText(new_text)
            self.vad_indicator.setStyleSheet(new_style)

    def animate_speaker_update(self, text, confidence, color):
        """Smooth fade animation for speaker updates"""
        fade_out = QPropertyAnimation(self.speaker_opacity, b"opacity")
        fade_out.setDuration(150)
        fade_out.setStartValue(1.0)
        fade_out.setEndValue(0.3)
        fade_out.setEasingCurve(QEasingCurve.Type.InOutQuad)
        
        def update_text(text, color, confidence):
            self.speaker_label.setText(text)
            self.speaker_label.setStyleSheet(f"color: {color}; font-size: 26px; font-weight: bold; background: transparent;")
            self.confidence_label.setText(confidence)
            
            fade_in = QPropertyAnimation(self.speaker_opacity, b"opacity")
            fade_in.setDuration(150)
            fade_in.setStartValue(0.3)
            fade_in.setEndValue(1.0)
            fade_in.setEasingCurve(QEasingCurve.Type.InOutQuad)
            fade_in.start()
        
        fade_out.finished.connect(lambda: update_text(text, color, confidence))
        fade_out.start()

    def start_calibration(self):
        self.status_label.setText("Status: Calibrating... (3s)")
        self.is_calibrating = True
        self.calibration_buffer = []
        self.calibrate_btn.setEnabled(False)

    def refresh_profiles(self):
        self.profiles_list.clear()
        if self.speaker_id:
            self.speaker_id.profiles = self.speaker_id.db.get_all_profiles()
            profiles = self.speaker_id.profiles
            for profile in profiles:
                item_text = f"{profile['name']} · {profile['sample_count']} samples · ID: {profile['id'][:8]}"
                item = QListWidgetItem(item_text)
                item.setData(Qt.ItemDataRole.UserRole, profile['id'])
                self.profiles_list.addItem(item)

    def rename_profile_dialog(self):
        current_item = self.profiles_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, "No Selection", "Please select a profile to rename.")
            return
        
        profile_id = current_item.data(Qt.ItemDataRole.UserRole)
        current_name = current_item.text().split(" · ")[0]
        
        new_name, ok = QInputDialog.getText(self,  "Rename Profile", 
                                           f"Enter new name for '{current_name}':",
                                           text=current_name)
        if ok and new_name:
            self.speaker_id.db.rename_profile(profile_id, new_name)
            self.refresh_profiles()
            self.add_event(f"Renamed profile to '{new_name}'")

    def merge_profiles_dialog(self):
        selected_items = self.profiles_list.selectedItems()
        if len(selected_items) != 2:
            QMessageBox.warning(self, "Invalid Selection", 
                              "Please select exactly 2 profiles to merge.\n(Hold Ctrl to select multiple)")
            return
        
        source_id = selected_items[0].data(Qt.ItemDataRole.UserRole)
        target_id = selected_items[1].data(Qt.ItemDataRole.UserRole)
        source_name = selected_items[0].text().split(" · ")[0]
        target_name = selected_items[1].text().split(" · ")[0]
        
        reply = QMessageBox.question(self, "Confirm Merge",
                                    f"Merge '{source_name}' into '{target_name}'?\n\n" +
                                    f"This will:\n- Combine embeddings\n- Delete '{source_name}'\n- Keep '{target_name}'",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        
        if reply == QMessageBox.StandardButton.Yes:
            success = self.speaker_id.db.merge_profiles(source_id, target_id)
            if success:
                self.refresh_profiles()
                self.add_event(f"Merged '{source_name}' into '{target_name}'")
            else:
                QMessageBox.critical(self, "Error", "Failed to merge profiles.")

    def delete_profile_dialog(self):
        current_item = self.profiles_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, "No Selection", "Please select a profile to delete.")
            return
        
        profile_id = current_item.data(Qt.ItemDataRole.UserRole)
        profile_name = current_item.text().split(" · ")[0]
        
        reply = QMessageBox.question(self, "Confirm Delete",
                                    f"Delete profile '{profile_name}'?\n\nThis cannot be undone.",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        
        if reply == QMessageBox.StandardButton.Yes:
            self.speaker_id.db.delete_profile(profile_id)
            self.refresh_profiles()
            self.add_event(f"Deleted profile '{profile_name}'")

    def add_event(self, event_text):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.event_history.append(f"[{timestamp}] {event_text}")
        self.history_list.append(f"<span style='color: #888;'>[{timestamp}]</span> <span style='color: #e0e0e0;'>{event_text}</span>")
        
    def clear_history(self):
        self.event_history.clear()
        self.history_list.clear()

    def update_loop(self):
        while not self.audio_capture.queue.empty():
            chunk = self.audio_capture.queue.get()
            chunk = chunk.flatten()

            if self.is_calibrating:
                self.calibration_buffer.append(chunk)
                if len(self.calibration_buffer) * CHUNK_SIZE >= SAMPLE_RATE * 3:
                    full_noise = np.concatenate(self.calibration_buffer)
                    self.noise_profile = full_noise
                    self.is_calibrating = False
                    self.status_label.setText("Status: Ready")
                    self.calibrate_btn.setEnabled(True)
                    self.add_event("✅ Noise profile captured")
                continue

            processed_chunk = chunk
            if self.noise_profile is not None:
                try:
                    processed_chunk = nr.reduce_noise(y=chunk, sr=SAMPLE_RATE, y_noise=self.noise_profile, 
                                                     stationary=True, n_fft=512, win_length=512, hop_length=128)
                except:
                    pass

            vad_prob = self.vad.process(processed_chunk)
            is_speech = vad_prob > 0.5
            self.animate_vad_indicator(is_speech)

            if self.speaker_id:
                if is_speech:
                    self.speech_buffer.append(processed_chunk)
                    self.is_speaking = True
                    self.silence_counter = 0
                else:
                    if self.is_speaking:
                        self.silence_counter += 1
                        if self.silence_counter > 10:
                            self.process_speech_segment()
                            self.is_speaking = False
                            self.speech_buffer = []
                            self.silence_counter = 0

            self.audio_buffer = np.roll(self.audio_buffer, -len(processed_chunk))
            self.audio_buffer[-len(processed_chunk):] = processed_chunk

        self.plot_curve.setData(self.audio_buffer)

    def process_speech_segment(self):
        if not self.speech_buffer:
            return
            
        full_audio = np.concatenate(self.speech_buffer)
        duration = len(full_audio) / SAMPLE_RATE
        
        if duration < MIN_SPEECH_DURATION:
            return

        if self.identification_worker and self.identification_worker.isRunning():
            print("Previous identification still running, skipped")
            return

        self.status_label.setText("Status: 🔍 Identifying...")
        
        self.identification_worker = IdentificationWorker(self.speaker_id, full_audio)
        self.identification_worker.finished.connect(self.on_identification_completed)
        self.identification_worker.start()

    def on_identification_completed(self, result):
        """Callback for async identification completion"""
        text = ""
        confidence = ""
        color = ""
        if result['status'] == 'known':
            text = f"✅ {result['name']}"
            confidence = f"Confidence: {result['score']:.2f}"
            color = "#4CFF50"
            self.add_event(f"✅ Identified: {result['name']} (conf: {result['score']:.2f})")
        elif result['status'] == 'new':
            text = f"🆕 {result['name']}"
            confidence = "Status: New Profile Created"
            color = "#00e5ff"
            self.add_event(f"🆕 New speaker: {result['name']}")
            self.refresh_profiles()
        elif result['status'] == 'error':
            text = "❌ Error"
            confidence = f"Error: {result.get('msg', 'Unknown')[:50]}"
            color = "#f44336"
            self.add_event(f"❌ Error: {result.get('msg', 'Unknown')[:50]}")
        else:
            text = f"❓ Uncertain"
            confidence = f"Best match: {result.get('best_guess', '?')} ({result['score']:.2f})"
            color = "#FF9800"
            self.add_event(f"❓ Uncertain identification (score: {result['score']:.2f})")
        self.refresh_profiles()
        self.animate_speaker_update(text, confidence, color)
        self.status_label.setText("Status: Ready")

    def closeEvent(self, event):
        self.audio_capture.stop()
        if self.identification_worker and self.identification_worker.isRunning():
            self.identification_worker.wait()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VoicePrintApp()
    window.show()
    sys.exit(app.exec())