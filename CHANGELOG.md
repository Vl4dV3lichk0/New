# VoicePrint ID - Changelog

## v0.2 (Current) - 2025-11-21

### New Features
- **Async Identification** (QThread): Идентификация теперь выполняется в фоновом потоке, UI не зависает
- **Profile Rename**: Переименование профилей через double-click или кнопку "Rename"
- **Profile Merge**: Слияние двух профилей с взвешенным усреднением эмбеддингов
- **Profile Delete**: Удаление профилей с подтверждением
- **Enhanced UI**: Кнопки управления профилями в панели Profiles

### Improvements
- Более отзывчивый UI во время идентификации
- Обновление заголовка окна: "VoicePrint ID v0.2"
- Улучшенная обработка ошибок при идентификации

### Technical Changes
- `IdentificationWorker` (QThread) для асинхронной обработки
- `SpeakerDatabase.rename_profile()` - переименование профиля
- `SpeakerDatabase.merge_profiles()` - слияние профилей с weighted average
- `SpeakerDatabase.delete_profile()` - удаление профиля

---

## v0.1 - 2025-11-21

### Core Features
- **Audio Pipeline**
  - Real-time audio capture with `sounddevice`
  - Noise reduction with calibration (3s silence)
  - Silero VAD for speech detection
  - Real-time waveform visualization (`pyqtgraph`)

- **Identification Engine**
  - ECAPA-TDNN embeddings via `speechbrain`
  - SQLite database for speaker profiles
  - Cosine similarity matching
  - Auto-creation of new profiles

- **User Interface**
  - Split-panel layout (visualization + management)
  - Speaker profiles panel with statistics
  - Event history log with timestamps
  - Current speaker card with confidence display

### Technical Stack
- Python 3.x
- PyQt6 for GUI
- torch + torchaudio for ML
- speechbrain for ECAPA-TDNN
- SQLite for persistence

---

## Future Roadmap

### v0.3 (Planned)
- [ ] Speaker diarization (multiple concurrent speakers)
- [ ] Export/Import database
- [ ] Audio segment playback in history
- [ ] Custom avatars for profiles

### v0.4 (Planned)
- [ ] GPU acceleration (CUDA)
- [ ] Improved thresholds tuning UI
- [ ] Real-time confidence visualization
- [ ] Multiple language support for UI
