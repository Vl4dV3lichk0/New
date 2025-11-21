"""
VoicePrint ID - Прототип с интеграцией ECAPA-TDNN
Захват аудио -> Шумоподавление -> VAD -> Извлечение эмбеддингов -> Идентификация
"""

import sys
import numpy as np
import sounddevice as sd
import torch
import torchaudio
from collections import deque
from scipy import signal
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                              QHBoxLayout, QLabel, QPushButton, QProgressBar,
                              QSlider, QGroupBox, QGridLayout)
from PyQt6.QtCore import QTimer, pyqtSignal, QObject, Qt, QThread
from PyQt6.QtGui import QPainter, QColor, QPen, QFont
import warnings
warnings.filterwarnings('ignore')

# Константы
SAMPLE_RATE = 16000  # Hz
BLOCK_SIZE = 512     # 32ms блоки (требование Silero VAD!)
BUFFER_DURATION = 3  # секунды для визуализации
SPEECH_SEGMENT_MIN = 1.0  # минимальная длительность сегмента для обработки (сек)
SPEECH_SEGMENT_MAX = 10.0  # максимальная длительность сегмента (сек)

# Пороги для идентификации (по умолчанию)
DEFAULT_THRESHOLD_KNOWN = 0.75    # Порог уверенной идентификации (выше = строже)
DEFAULT_THRESHOLD_NEW = 0.60      # Порог создания нового профиля (ниже = строже)


class SpectralNoiseReducer:
    """Шумоподавление методом спектрального вычитания"""
    
    def __init__(self, sample_rate=16000, noise_frames=10):
        self.sample_rate = sample_rate
        self.noise_profile = None
        self.noise_frames_collected = 0
        self.noise_frames_needed = noise_frames
        self.frame_length = 512
        self.hop_length = 128
        
    def update_noise_profile(self, audio):
        """Обновление профиля шума"""
        if self.noise_frames_collected < self.noise_frames_needed:
            # STFT
            f, t, Zxx = signal.stft(audio, fs=self.sample_rate, 
                                     nperseg=self.frame_length,
                                     noverlap=self.frame_length - self.hop_length)
            magnitude = np.abs(Zxx)
            
            if self.noise_profile is None:
                self.noise_profile = magnitude
            else:
                self.noise_profile += magnitude
            
            self.noise_frames_collected += 1
            
            if self.noise_frames_collected == self.noise_frames_needed:
                self.noise_profile /= self.noise_frames_needed
                print("✓ Профиль шума построен")
    
    def reduce_noise(self, audio):
        """Применение шумоподавления"""
        if self.noise_profile is None:
            return audio
        
        # STFT входного сигнала
        f, t, Zxx = signal.stft(audio, fs=self.sample_rate,
                                 nperseg=self.frame_length,
                                 noverlap=self.frame_length - self.hop_length)
        
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # Спектральное вычитание
        noise_estimate = self.noise_profile[:, :magnitude.shape[1]]
        clean_magnitude = np.maximum(magnitude - 2.0 * noise_estimate, 0.1 * magnitude)
        
        # Восстановление сигнала
        clean_Zxx = clean_magnitude * np.exp(1j * phase)
        _, clean_audio = signal.istft(clean_Zxx, fs=self.sample_rate,
                                       nperseg=self.frame_length,
                                       noverlap=self.frame_length - self.hop_length)
        
        return clean_audio[:len(audio)]


class VoiceProfile:
    """Класс для хранения голосового профиля"""
    
    def __init__(self, embedding, name="Неизвестный"):
        self.id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.name = name
        self.embedding = embedding  # усредненный эмбеддинг
        self.segment_count = 1
        self.first_seen = datetime.now()
        self.last_seen = datetime.now()
    
    def update_embedding(self, new_embedding, alpha=0.7):
        """Обновление эмбеддинга с экспоненциальным сглаживанием"""
        self.embedding = alpha * self.embedding + (1 - alpha) * new_embedding
        self.embedding = self.embedding / (np.linalg.norm(self.embedding) + 1e-8)
        self.segment_count += 1
        self.last_seen = datetime.now()


class EmbeddingWorker(QThread):
    """Рабочий поток для извлечения эмбеддингов"""
    
    embedding_ready = pyqtSignal(object, object)  # embedding, segment_info
    
    def __init__(self, extractor):
        super().__init__()
        self.extractor = extractor
        self.segment = None
        self.segment_info = None
        
    def set_segment(self, segment, info):
        """Установка сегмента для обработки"""
        self.segment = segment
        self.segment_info = info
        
    def run(self):
        """Извлечение эмбеддинга в фоновом потоке"""
        if self.segment is not None:
            embedding = self.extractor.extract_embedding(self.segment)
            self.embedding_ready.emit(embedding, self.segment_info)


class EmbeddingExtractor:
    """Класс для извлечения голосовых эмбеддингов с использованием ECAPA-TDNN"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Устройство для ECAPA-TDNN: {self.device}")
        
        # Патч для совместимости torchaudio
        self._apply_torchaudio_patch()
        
        # Загрузка модели
        print("Загрузка ECAPA-TDNN модели...")
        self.model = None
        self.use_direct_model = False
        self.compute_features = None
        
        # Попытка 1: Новый API SpeechBrain
        try:
            print("   Попытка 1: speechbrain.inference.speaker...")
            from speechbrain.inference.speaker import EncoderClassifier
            
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="tmpdir_ecapa",
                run_opts={"device": str(self.device)}
            )
            print("✓ ECAPA-TDNN загружен успешно (новый API)")
            return
        except Exception as e:
            print(f"   ✗ Не удалось: {e}")
        
        # Попытка 2: Старый API SpeechBrain
        try:
            print("   Попытка 2: speechbrain.pretrained...")
            from speechbrain.pretrained import EncoderClassifier
            
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="tmpdir_ecapa",
                run_opts={"device": str(self.device)}
            )
            print("✓ ECAPA-TDNN загружен успешно (старый API)")
            return
        except Exception as e:
            print(f"   ✗ Не удалось: {e}")
        
        # Попытка 3: Загрузка напрямую через torch.hub
        try:
            print("   Попытка 3: прямая загрузка модели через torch...")
            import torchaudio
            from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
            
            # Создаем экстрактор признаков (пробуем разные пути импорта)
            try:
                from speechbrain.processing.features import Fbank
                self.compute_features = Fbank(n_mels=80)
            except ImportError:
                try:
                    from speechbrain.lobes.features import Fbank
                    self.compute_features = Fbank(n_mels=80)
                except ImportError:
                    # Используем torchaudio напрямую
                    self.compute_features = torchaudio.transforms.MelSpectrogram(
                        sample_rate=16000,
                        n_fft=400,
                        win_length=400,
                        hop_length=160,
                        n_mels=80
                    )
            
            # Создаем модель напрямую
            self.model = ECAPA_TDNN(
                input_size=80,  # мел-спектрограмма
                device=self.device,
                lin_neurons=192,
                activation=torch.nn.LeakyReLU,
                channels=[1024, 1024, 1024, 1024, 3072],
                kernel_sizes=[5, 3, 3, 3, 1],
                dilations=[1, 2, 3, 4, 1],
                attention_channels=128,
                res2net_scale=8,
                se_channels=128,
                global_context=True
            ).to(self.device)
            
            # Загружаем веса
            import os
            weights_path = os.path.expanduser("~/.cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/*/embedding_model.ckpt")
            import glob
            weights_files = glob.glob(weights_path.replace("*", "**"), recursive=True)
            if weights_files:
                checkpoint = torch.load(weights_files[0], map_location=self.device)
                self.model.load_state_dict(checkpoint)
                self.use_direct_model = True
                self.model.eval()
                print("✓ ECAPA-TDNN загружен напрямую")
                return
            else:
                raise FileNotFoundError("Веса модели не найдены в кэше")
                
        except Exception as e:
            print(f"   ✗ Не удалось: {e}")
        
        print("❌ Не удалось загрузить ECAPA-TDNN ни одним способом")
        print("Выполните: pip install --upgrade 'huggingface_hub>=0.20.0' 'speechbrain>=1.0.0'")
        self.model = None
    
    def _apply_torchaudio_patch(self):
        """Патч для совместимости с новыми версиями torchaudio"""
        try:
            if not hasattr(torchaudio, 'list_audio_backends'):
                # Добавляем отсутствующую функцию для совместимости
                def list_audio_backends():
                    return ['soundfile', 'sox_io']
                torchaudio.list_audio_backends = list_audio_backends
                print("✓ Применен патч совместимости torchaudio")
        except Exception as e:
            print(f"⚠️  Не удалось применить патч: {e}")
    
    def extract_embedding(self, audio_segment):
        """Извлечение эмбеддинга из аудио сегмента"""
        if self.model is None:
            print("❌ Модель не загружена")
            return None
        
        try:
            print(f"   Длина аудио: {len(audio_segment)} сэмплов")
            
            # Конвертация в тензор
            if isinstance(audio_segment, np.ndarray):
                audio_tensor = torch.FloatTensor(audio_segment).unsqueeze(0)
            else:
                audio_tensor = audio_segment.unsqueeze(0)
            
            print(f"   Размер тензора: {audio_tensor.shape}")
            print("   Запуск модели ECAPA-TDNN...")
            
            # Извлечение эмбеддинга
            with torch.no_grad():
                if self.use_direct_model:
                    # Для прямой модели - нужно сначала извлечь мел-спектрограмму
                    print("   Извлечение мел-спектрограммы...")
                    audio_tensor = audio_tensor.to(self.device)
                    
                    # Извлекаем фичи
                    feats = self.compute_features(audio_tensor)
                    
                    # Проверяем, какой формат вернул экстрактор
                    if len(feats.shape) == 2:  # (freq, time) для torchaudio
                        feats = feats.unsqueeze(0)  # добавляем batch -> (batch, freq, time)
                    elif len(feats.shape) == 3:  # уже (batch, freq, time)
                        pass
                    else:
                        raise ValueError(f"Неожиданный формат фичей: {feats.shape}")
                    
                    # Применяем log для мел-спектрограммы
                    feats = torch.log(feats + 1e-8)
                    
                    # ECAPA-TDNN ожидает формат: (batch, channels=80, time)
                    # У нас уже правильный формат после MelSpectrogram!
                    
                    print(f"   Размер признаков: {feats.shape}")
                    
                    # Получаем эмбеддинг из модели
                    embedding = self.model(feats)
                    embedding = embedding.squeeze().cpu().numpy()
                else:
                    # Для SpeechBrain API
                    embedding = self.model.encode_batch(audio_tensor)
                    embedding = embedding.squeeze().cpu().numpy()
            
            print(f"   ✓ Эмбеддинг получен: {embedding.shape}")
            
            # Нормализация
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            return embedding
            
        except Exception as e:
            print(f"❌ Ошибка извлечения эмбеддинга: {e}")
            import traceback
            traceback.print_exc()
            return None


class SpeakerIdentifier:
    """Класс для идентификации дикторов"""
    
    def __init__(self, threshold_known=DEFAULT_THRESHOLD_KNOWN, threshold_new=DEFAULT_THRESHOLD_NEW):
        self.profiles = []  # список профилей
        self.threshold_known = threshold_known
        self.threshold_new = threshold_new
        self.unknown_counter = 0
    
    def update_thresholds(self, threshold_known, threshold_new):
        """Обновление порогов в реальном времени"""
        self.threshold_known = threshold_known
        self.threshold_new = threshold_new
        print(f"🔧 Пороги обновлены: Known={threshold_known:.2f}, New={threshold_new:.2f}")
    
    def cosine_similarity(self, emb1, emb2):
        """Вычисление косинусного сходства"""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)
    
    def identify_or_create(self, embedding):
        """Идентификация или создание нового профиля"""
        if embedding is None:
            return None, 0.0, "error"
        
        # Если база пустая - создаем первый профиль
        if len(self.profiles) == 0:
            self.unknown_counter += 1
            profile = VoiceProfile(embedding, f"Спикер {self.unknown_counter}")
            self.profiles.append(profile)
            return profile, 1.0, "new"
        
        # Ищем наиболее похожий профиль
        best_similarity = -1
        best_profile = None
        
        for profile in self.profiles:
            similarity = self.cosine_similarity(embedding, profile.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_profile = profile
        
        # Принятие решения на основе порогов
        if best_similarity >= self.threshold_known:
            # Уверенная идентификация - обновляем профиль
            best_profile.update_embedding(embedding)
            return best_profile, best_similarity, "identified"
        
        elif best_similarity <= self.threshold_new:
            # Создаем новый профиль
            self.unknown_counter += 1
            profile = VoiceProfile(embedding, f"Спикер {self.unknown_counter}")
            self.profiles.append(profile)
            return profile, best_similarity, "new"
        
        else:
            # Серая зона - неуверенное сопоставление
            return best_profile, best_similarity, "uncertain"


class AudioProcessor(QObject):
    """Класс для обработки аудиопотока в реальном времени"""
    
    audio_processed = pyqtSignal(np.ndarray, np.ndarray, bool)
    speaker_identified = pyqtSignal(str, str, float, str)  # name, id, confidence, status
    processing_status = pyqtSignal(str)  # статус обработки
    
    def __init__(self):
        super().__init__()
        self.sample_rate = SAMPLE_RATE
        self.block_size = BLOCK_SIZE
        self.stream = None
        self.is_running = False
        
        # Инициализация компонентов
        self.noise_reducer = SpectralNoiseReducer(sample_rate=self.sample_rate)
        self.embedding_extractor = EmbeddingExtractor()
        self.speaker_identifier = SpeakerIdentifier()
        
        # Рабочий поток для эмбеддингов
        self.embedding_worker = EmbeddingWorker(self.embedding_extractor)
        self.embedding_worker.embedding_ready.connect(self.on_embedding_ready)
        self.is_processing = False
        
        # Буфер для накопления речевых сегментов
        self.speech_buffer = []
        self.is_speech_active = False
        self.silence_counter = 0
        self.silence_threshold = 10  # ~0.3 сек тишины для завершения сегмента
        
        # Загрузка Silero VAD
        print("Загрузка Silero VAD модели...")
        try:
            self.vad_model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False
            )
            self.get_speech_timestamps = utils[0]
            print("✓ Silero VAD загружен успешно")
        except Exception as e:
            print(f"✗ Ошибка загрузки VAD: {e}")
            self.vad_model = None
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback для обработки входящего аудио"""
        if status:
            print(f"Статус аудио: {status}")
        
        # Получаем моно сигнал
        audio_chunk = indata[:, 0].copy()
        
        # Обновление профиля шума
        self.noise_reducer.update_noise_profile(audio_chunk)
        
        # Шумоподавление
        try:
            clean_audio = self.noise_reducer.reduce_noise(audio_chunk)
        except Exception as e:
            clean_audio = audio_chunk
        
        # VAD (детектирование речи)
        vad_active = False
        if self.vad_model is not None and len(clean_audio) == 512:
            try:
                # Нормализация аудио для VAD
                audio_normalized = clean_audio / (np.abs(clean_audio).max() + 1e-8)
                audio_tensor = torch.FloatTensor(audio_normalized)
                
                # Получаем вероятность речи
                speech_prob = self.vad_model(audio_tensor, self.sample_rate).item()
                vad_active = speech_prob > 0.3
                
            except Exception as e:
                pass
        
        # Управление буфером речевых сегментов
        if vad_active:
            self.speech_buffer.append(clean_audio)
            self.silence_counter = 0
            if not self.is_speech_active:
                self.is_speech_active = True
                print("🎤 Начало речи")
        else:
            if self.is_speech_active:
                self.silence_counter += 1
                if self.silence_counter >= self.silence_threshold:
                    # Завершение сегмента речи
                    self.process_speech_segment()
                    self.is_speech_active = False
                    self.silence_counter = 0
        
        # Отправка данных в UI
        self.audio_processed.emit(audio_chunk, clean_audio, vad_active)
    
    def process_speech_segment(self):
        """Обработка накопленного сегмента речи"""
        if len(self.speech_buffer) == 0:
            return
        
        if self.is_processing:
            print("⚠️  Предыдущий сегмент еще обрабатывается, пропускаем")
            self.speech_buffer = []
            return
        
        # Объединяем буфер
        segment = np.concatenate(self.speech_buffer)
        duration = len(segment) / self.sample_rate
        
        print(f"📊 Сегмент речи: {duration:.2f} сек, {len(segment)} сэмплов")
        
        # Проверка длительности
        if duration < SPEECH_SEGMENT_MIN:
            print(f"⚠️  Сегмент слишком короткий (< {SPEECH_SEGMENT_MIN} сек)")
            self.speech_buffer = []
            return
        
        if duration > SPEECH_SEGMENT_MAX:
            print(f"⚠️  Сегмент слишком длинный, обрезаем до {SPEECH_SEGMENT_MAX} сек")
            segment = segment[:int(SPEECH_SEGMENT_MAX * self.sample_rate)]
        
        # Отправляем в фоновый поток
        self.is_processing = True
        self.processing_status.emit("processing")
        print("🔍 Извлечение эмбеддинга в фоновом потоке...")
        
        segment_info = {
            'duration': duration,
            'samples': len(segment)
        }
        
        self.embedding_worker.set_segment(segment.copy(), segment_info)
        self.embedding_worker.start()
        
        # Очистка буфера
        self.speech_buffer = []
    
    def on_embedding_ready(self, embedding, segment_info):
        """Callback когда эмбеддинг готов"""
        self.is_processing = False
        
        if embedding is not None:
            print("✓ Эмбеддинг получен, начинаем идентификацию...")
            # Идентификация
            profile, confidence, status = self.speaker_identifier.identify_or_create(embedding)
            
            if profile:
                print(f"✅ {status.upper()}: {profile.name} (confidence: {confidence:.3f})")
                self.speaker_identified.emit(profile.name, profile.id, confidence, status)
                self.processing_status.emit("done")
        else:
            print("❌ Не удалось получить эмбеддинг")
            self.processing_status.emit("error")
    
    def start(self):
        """Запуск аудиопотока"""
        if not self.is_running:
            try:
                self.stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    blocksize=self.block_size,
                    channels=1,
                    callback=self.audio_callback,
                    dtype=np.float32
                )
                self.stream.start()
                self.is_running = True
                print("✓ Аудиопоток запущен")
            except Exception as e:
                print(f"✗ Ошибка запуска аудио: {e}")
    
    def stop(self):
        """Остановка аудиопотока"""
        if self.is_running and self.stream:
            # Обработка оставшегося сегмента
            if self.is_speech_active and len(self.speech_buffer) > 0:
                self.process_speech_segment()
            
            self.stream.stop()
            self.stream.close()
            self.is_running = False
            print("✓ Аудиопоток остановлен")


class WaveformWidget(QWidget):
    """Виджет для отображения осциллограммы"""
    
    def __init__(self, title="Сигнал", color=QColor(0, 255, 0)):
        super().__init__()
        self.title = title
        self.color = color
        self.buffer = deque(maxlen=SAMPLE_RATE * BUFFER_DURATION)
        self.setMinimumHeight(150)
    
    def update_data(self, data):
        """Обновление данных для отображения"""
        self.buffer.extend(data)
        self.update()
    
    def paintEvent(self, event):
        """Отрисовка осциллограммы"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Фон
        painter.fillRect(self.rect(), QColor(20, 20, 30))
        
        # Заголовок
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(10, 20, self.title)
        
        if len(self.buffer) < 2:
            return
        
        # Отрисовка формы волны
        width = self.width()
        height = self.height()
        center_y = height // 2
        
        data = np.array(list(self.buffer))
        step = max(1, len(data) // width)
        samples = data[::step]
        
        pen = QPen(self.color)
        pen.setWidthF(1.5)
        painter.setPen(pen)
        
        for i in range(len(samples) - 1):
            x1 = int(i * width / len(samples))
            x2 = int((i + 1) * width / len(samples))
            y1 = int(center_y - samples[i] * (height * 0.4))
            y2 = int(center_y - samples[i + 1] * (height * 0.4))
            painter.drawLine(x1, y1, x2, y2)
        
        # Центральная линия
        center_pen = QPen(QColor(80, 80, 80))
        center_pen.setWidth(1)
        center_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(center_pen)
        painter.drawLine(0, center_y, width, center_y)


class SpeakerCard(QWidget):
    """Карточка текущего спикера"""
    
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.current_speaker = "Ожидание..."
        self.confidence = 0.0
        self.status = "waiting"
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # Имя спикера
        self.name_label = QLabel("Ожидание речи...")
        self.name_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #00d4ff;")
        layout.addWidget(self.name_label)
        
        # Прогресс-бар уверенности
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setValue(0)
        self.confidence_bar.setTextVisible(True)
        self.confidence_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #555;
                border-radius: 5px;
                text-align: center;
                background-color: #2a2a3e;
            }
            QProgressBar::chunk {
                background-color: #00d4ff;
            }
        """)
        layout.addWidget(self.confidence_bar)
        
        # Статус
        self.status_label = QLabel("Статус: Ожидание")
        self.status_label.setStyleSheet("font-size: 14px; color: #aaa;")
        layout.addWidget(self.status_label)
    
    def update_speaker(self, name, confidence, status):
        """Обновление информации о спикере"""
        self.current_speaker = name
        self.confidence = confidence
        self.status = status
        
        self.name_label.setText(f"🎤 {name}")
        self.confidence_bar.setValue(int(confidence * 100))
        
        # Цвет в зависимости от статуса
        if status == "identified":
            color = "#00ff88"
            status_text = "✅ Идентифицирован"
        elif status == "new":
            color = "#00d4ff"
            status_text = "🆕 Новый профиль"
        elif status == "uncertain":
            color = "#ffaa00"
            status_text = "⚠️  Неуверенное сопоставление"
        else:
            color = "#ff6b6b"
            status_text = "❌ Ошибка"
        
        self.name_label.setStyleSheet(f"font-size: 24px; font-weight: bold; color: {color};")
        self.status_label.setText(f"Статус: {status_text} | Уверенность: {confidence:.1%}")


class MainWindow(QMainWindow):
    """Главное окно приложения"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VoicePrint ID - Прототип с ECAPA-TDNN")
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet("background-color: #1a1a2e; color: #eee;")
        
        # Инициализация аудио процессора
        self.audio_processor = AudioProcessor()
        self.audio_processor.audio_processed.connect(self.on_audio_processed)
        self.audio_processor.speaker_identified.connect(self.on_speaker_identified)
        self.audio_processor.processing_status.connect(self.on_processing_status)
        
        # Создание UI
        self.init_ui()
        
    def init_ui(self):
        """Инициализация интерфейса"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Заголовок
        title = QLabel("🎙️ VoicePrint ID - Система идентификации дикторов")
        title.setStyleSheet("font-size: 24px; font-weight: bold; color: #00d4ff;")
        layout.addWidget(title)
        
        # Статус панель
        status_layout = QHBoxLayout()
        
        self.status_label = QLabel("Статус: Остановлен")
        self.status_label.setStyleSheet("font-size: 14px; color: #ff6b6b;")
        status_layout.addWidget(self.status_label)
        
        status_layout.addStretch()
        
        self.vad_indicator = QLabel("🔴 Речь не обнаружена")
        self.vad_indicator.setStyleSheet("font-size: 14px; color: #888;")
        status_layout.addWidget(self.vad_indicator)
        
        self.profiles_label = QLabel("Профилей: 0")
        self.profiles_label.setStyleSheet("font-size: 14px; color: #00d4ff;")
        status_layout.addWidget(self.profiles_label)
        
        layout.addLayout(status_layout)
        
        # Карточка текущего спикера
        self.speaker_card = SpeakerCard()
        layout.addWidget(self.speaker_card)
        
        # Виджеты осциллограмм
        self.raw_waveform = WaveformWidget("Входной сигнал (RAW)", QColor(100, 150, 255))
        layout.addWidget(self.raw_waveform)
        
        self.clean_waveform = WaveformWidget("Очищенный сигнал (после шумоподавления)", QColor(0, 255, 150))
        layout.addWidget(self.clean_waveform)
        
        # Панель настройки порогов
        self.create_threshold_controls(layout)
        
        # Кнопки управления
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("▶️ Запустить захват")
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #00d4ff;
                color: #1a1a2e;
                font-size: 16px;
                font-weight: bold;
                padding: 12px;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: #00a8cc;
            }
        """)
        self.start_btn.clicked.connect(self.start_capture)
        button_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹️ Остановить")
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff6b6b;
                color: white;
                font-size: 16px;
                font-weight: bold;
                padding: 12px;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: #cc5555;
            }
        """)
        self.stop_btn.clicked.connect(self.stop_capture)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)
        
        layout.addLayout(button_layout)
        
        # Информационная панель
        info = QLabel(
            "📊 Прототип с ECAPA-TDNN:\n"
            "• Захват и шумоподавление\n"
            "• Детектирование речи (Silero VAD)\n"
            "• Извлечение эмбеддингов (ECAPA-TDNN)\n"
            "• Автоматическая идентификация дикторов"
        )
        info.setStyleSheet("font-size: 12px; color: #aaa; margin-top: 10px;")
        layout.addWidget(info)
    
    def create_threshold_controls(self, parent_layout):
        """Создание панели управления порогами идентификации"""
        group = QGroupBox("⚙️ Настройка порогов идентификации")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #00d4ff;
                border: 2px solid #00d4ff;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        
        layout = QGridLayout()
        layout.setSpacing(15)
        
        # Порог идентификации (Known)
        known_label = QLabel("🎯 Порог идентификации (выше = строже):")
        known_label.setStyleSheet("color: #eee; font-size: 13px;")
        layout.addWidget(known_label, 0, 0)
        
        self.threshold_known_value = QLabel(f"{DEFAULT_THRESHOLD_KNOWN:.2f}")
        self.threshold_known_value.setStyleSheet("color: #00ff88; font-size: 14px; font-weight: bold;")
        layout.addWidget(self.threshold_known_value, 0, 1)
        
        self.threshold_known_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_known_slider.setMinimum(50)  # 0.50
        self.threshold_known_slider.setMaximum(95)  # 0.95
        self.threshold_known_slider.setValue(int(DEFAULT_THRESHOLD_KNOWN * 100))
        self.threshold_known_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #555;
                height: 8px;
                background: #2a2a3e;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #00d4ff;
                border: 2px solid #00a8cc;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:hover {
                background: #00ffdd;
            }
        """)
        self.threshold_known_slider.valueChanged.connect(self.on_threshold_changed)
        layout.addWidget(self.threshold_known_slider, 0, 2)
        
        # Описание Known
        known_desc = QLabel("↑ Если один голос разбивается на несколько профилей - ПОНИЗЬТЕ")
        known_desc.setStyleSheet("color: #888; font-size: 11px; font-style: italic;")
        layout.addWidget(known_desc, 1, 0, 1, 3)
        
        # Порог создания нового профиля (New)
        new_label = QLabel("🆕 Порог нового профиля (ниже = строже):")
        new_label.setStyleSheet("color: #eee; font-size: 13px;")
        layout.addWidget(new_label, 2, 0)
        
        self.threshold_new_value = QLabel(f"{DEFAULT_THRESHOLD_NEW:.2f}")
        self.threshold_new_value.setStyleSheet("color: #ff9500; font-size: 14px; font-weight: bold;")
        layout.addWidget(self.threshold_new_value, 2, 1)
        
        self.threshold_new_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_new_slider.setMinimum(40)  # 0.40
        self.threshold_new_slider.setMaximum(85)  # 0.85
        self.threshold_new_slider.setValue(int(DEFAULT_THRESHOLD_NEW * 100))
        self.threshold_new_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #555;
                height: 8px;
                background: #2a2a3e;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #ff9500;
                border: 2px solid #cc7700;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:hover {
                background: #ffaa00;
            }
        """)
        self.threshold_new_slider.valueChanged.connect(self.on_threshold_changed)
        layout.addWidget(self.threshold_new_slider, 2, 2)
        
        # Описание New
        new_desc = QLabel("↑ Если разные голоса попадают в один профиль - ПОНИЗЬТЕ")
        new_desc.setStyleSheet("color: #888; font-size: 11px; font-style: italic;")
        layout.addWidget(new_desc, 3, 0, 1, 3)
        
        # Кнопка сброса
        reset_btn = QPushButton("🔄 Сбросить на умолчания")
        reset_btn.setStyleSheet("""
            QPushButton {
                background-color: #444;
                color: #eee;
                font-size: 12px;
                padding: 8px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #555;
            }
        """)
        reset_btn.clicked.connect(self.reset_thresholds)
        layout.addWidget(reset_btn, 4, 0, 1, 3)
        
        group.setLayout(layout)
        parent_layout.addWidget(group)
    
    def on_threshold_changed(self):
        """Обработка изменения порогов"""
        threshold_known = self.threshold_known_slider.value() / 100.0
        threshold_new = self.threshold_new_slider.value() / 100.0
        
        self.threshold_known_value.setText(f"{threshold_known:.2f}")
        self.threshold_new_value.setText(f"{threshold_new:.2f}")
        
        # Обновляем пороги в идентификаторе
        self.audio_processor.speaker_identifier.update_thresholds(threshold_known, threshold_new)
    
    def reset_thresholds(self):
        """Сброс порогов на значения по умолчанию"""
        self.threshold_known_slider.setValue(int(DEFAULT_THRESHOLD_KNOWN * 100))
        self.threshold_new_slider.setValue(int(DEFAULT_THRESHOLD_NEW * 100))
        print("🔄 Пороги сброшены на умолчания")
    
    def start_capture(self):
        """Запуск захвата аудио"""
        self.audio_processor.start()
        self.status_label.setText("Статус: Работает")
        self.status_label.setStyleSheet("font-size: 14px; color: #00ff88;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
    
    def stop_capture(self):
        """Остановка захвата"""
        self.audio_processor.stop()
        self.status_label.setText("Статус: Остановлен")
        self.status_label.setStyleSheet("font-size: 14px; color: #ff6b6b;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.vad_indicator.setText("🔴 Речь не обнаружена")
        self.vad_indicator.setStyleSheet("font-size: 14px; color: #888;")
    
    def on_audio_processed(self, raw_audio, clean_audio, vad_active):
        """Обработка нового аудио блока"""
        # Обновление осциллограмм
        self.raw_waveform.update_data(raw_audio)
        self.clean_waveform.update_data(clean_audio)
        
        # Обновление индикатора VAD
        if vad_active:
            self.vad_indicator.setText("🟢 РЕЧЬ ОБНАРУЖЕНА")
            self.vad_indicator.setStyleSheet("font-size: 14px; color: #00ff88; font-weight: bold;")
        else:
            self.vad_indicator.setText("🔴 Речь не обнаружена")
            self.vad_indicator.setStyleSheet("font-size: 14px; color: #888;")
    
    def on_speaker_identified(self, name, speaker_id, confidence, status):
        """Обработка идентификации спикера"""
        # Обновление карточки спикера
        self.speaker_card.update_speaker(name, confidence, status)
        
        # Обновление счетчика профилей
        profile_count = len(self.audio_processor.speaker_identifier.profiles)
        self.profiles_label.setText(f"Профилей: {profile_count}")
    
    def on_processing_status(self, status):
        """Обработка статуса обработки"""
        if status == "processing":
            self.speaker_card.name_label.setText("⏳ Обработка...")
        elif status == "done":
            pass  # Уже обновлено в on_speaker_identified
        elif status == "error":
            self.speaker_card.name_label.setText("❌ Ошибка обработки")
            self.speaker_card.name_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #ff6b6b;")
    
    def closeEvent(self, event):
        """Обработка закрытия окна"""
        self.audio_processor.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()