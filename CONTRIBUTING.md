# Contributing to SignBridge AI

Thank you for your interest in contributing! Here's how you can help.

## How to Contribute

### Reporting Bugs

1. Check if the issue already exists
2. Create a new issue with a clear title and description
3. Include steps to reproduce, expected vs actual behavior
4. Attach screenshots if relevant

### Feature Requests

1. Open a new issue with the "Feature Request" label
2. Describe the feature and its use case
3. Explain how it fits into the project

### Code Contributions

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes
4. Run tests: `cd backend && python -m pytest tests/`
5. Build frontend: `cd frontend && npm run build`
6. Commit with clear messages
7. Push and open a Pull Request

## Development Setup

### Frontend

```bash
cd frontend
npm install
npm run dev
```

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Code Style

- **Python**: Follow PEP 8, use type hints
- **TypeScript**: Use strict mode, define interfaces
- **CSS**: Use Tailwind utility classes

## Dataset Contributions

If you'd like to contribute ISL sign data:
1. Use `python tools/collect_data.py` to record sequences
2. Ensure recordings are high quality
3. Only contribute data you have the right to share
4. Follow the dataset format in `data/README.md`

## Code of Conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
