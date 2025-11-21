# Исправление ошибки [WinError 1314] при загрузке модели

## Проблема
При запуске приложения в Windows может возникнуть ошибка:
```
[WinError 1314] Клиент не обладает требуемыми правами
```

Это происходит потому, что `huggingface_hub` пытается создать символические ссылки (symlinks), для чего в Windows нужны права администратора.

## Решение 1: Переменная окружения (уже применено)

В `speaker_id.py` добавлена строка:
```python
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
```

## Решение 2: Запустить PowerShell от администратора

Если проблема сохраняется:

1. **Закройте текущий терминал**
2. **Откройте PowerShell от администратора**:
   - Правый клик на меню Пуск → "Windows PowerShell (администратор)"
3. **Перейдите в папку проекта**:
   ```powershell
   cd "c:\Users\vladv\OneDrive\Desktop\Рабочие моменты\диссертация\наработки\New"
   ```
4. **Активируйте виртуальное окружение**:
   ```powershell
   .\env\Scripts\Activate.ps1
   ```
5. **Запустите приложение**:
   ```powershell
   python voiceprint.py
   ```

## Решение 3: Удалить кэш и пересоздать

Если проблема остается:

```powershell
# Удалить кэш huggingface
Remove-Item -Path "$env:USERPROFILE\.cache\huggingface" -Recurse -Force

# Удалить локальные модели
Remove-Item -Path ".\pretrained_models" -Recurse -Force

# Запустить снова
python voiceprint.py
```

## Решение 4: Установить права разработчика (Windows 10+)

1. Настройки → Обновление и безопасность → Для разработчиков
2. Включить "Режим разработчика"
3. Перезагрузить компьютер
4. Запустить приложение

## Решение 5: Использовать старую версию huggingface_hub

Уже применено в `requirements.txt`:
```
huggingface_hub<0.27.0
```

Убедитесь, что установлена правильная версия:
```bash
pip show huggingface_hub
# Должно быть <0.27, например 0.26.x
```

Если нет, переустановите:
```bash
pip uninstall huggingface_hub
pip install "huggingface_hub<0.27"
```
