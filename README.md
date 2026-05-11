# AI Language Teacher on Modal

Modal-hosted LLM session brain for the Electron language teacher app.

Electron app repository: [akirahrkw/ai-language-teacher-electron](https://github.com/akirahrkw/ai-language-teacher-electron)

## Deploy

```bash
python -m modal deploy session_brain.py
```

## Test

```bash
python -m modal run session_brain.py
```

The deployed function is `generate_session_brain` in app `ai-language-teacher-on-modal`.
