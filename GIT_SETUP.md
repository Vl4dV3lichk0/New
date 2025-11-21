# Git Version Control - Manual Setup

## Инициализация репозитория и тег v0.1

Выполните следующие команды в терминале:

```bash
cd "c:\Users\vladv\OneDrive\Desktop\Рабочие моменты\диссертация\наработки\New"

# Инициализация Git
git init

# Добавить все файлы
git add .

# Первый коммит
git commit -m "Initial commit: VoicePrint ID v0.1

- Audio pipeline with VAD and noise reduction
- ECAPA-TDNN identification engine
- SQLite database for speaker profiles
- Advanced UI with profiles panel and history log"

# Создать тег v0.1
git tag -a v0.1 -m "Release v0.1: Basic identification system"

# Просмотр истории
git log --oneline --graph
```

## Для следующих коммитов (v0.2)

После реализации новых фич:

```bash
git add .
git commit -m "v0.2: Async identification and profile editing

- QThread-based async identification (no UI freeze)
- Profile rename functionality
- Profile merge functionality"

git tag -a v0.2 -m "Release v0.2: Advanced profile management"
```

## Проверка статуса

```bash
git status
git log --all --decorate --oneline --graph
git tag
```
