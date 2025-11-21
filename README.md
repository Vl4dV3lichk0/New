# VoicePrint ID - Real-time Speaker Identification

## Установка зависимостей

**Важно:** Для корректной работы необходимо установить зависимости в правильных версиях:

```bash
pip install -r requirements.txt
```

### Проблема с `huggingface_hub`

Если вы видите ошибку `hf_hub_download() got an unexpected keyword argument 'use_auth_token'`, выполните:

```bash
pip install "huggingface_hub<0.27"
```

## Запуск приложения

```bash
python voiceprint.py
```

**При первом запуске:** Приложение загрузит:
- Silero VAD модель (~2MB)
- ECAPA-TDNN модель для идентификации (~40MB)

Это может занять несколько минут.

## Использование

1. **Запустите приложение**: `python voiceprint.py`
2. **Калибровка шума** (опционально): Нажмите "Calibrate Noise (3s)" и сохраните тишину 3 секунды
3. **Говорите**: Произнесите фразу (минимум 1-2 секунды)
4. **Наблюдайте**: После паузы система определит говорящего:
   - **"Unknown 1 (New)"** - новый говорящий
   - **"Unknown 1 (0.85)"** - известный говорящий (число = уверенность)

## Структура проекта

- `voiceprint.py` - Главное приложение с GUI
- `speaker_id.py` - Модуль идентификации (ECAPA-TDNN + SQLite)
- `voiceprint.db` - База данных голосовых профилей (создается автоматически)
- `requirements.txt` - Зависимости
