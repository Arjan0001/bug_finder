# Predictive Engineering Intelligence Platform

Multi-agent AI system that analyzes GitHub repositories and predicts engineering risks using LangGraph and Google Gemini.

## Architecture

```
Data Agent → Analysis Agent → Risk Agent → Scoring Agent → Report Agent
```

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `.env` file:
```
GOOGLE_API_KEY=your_gemini_api_key
GITHUB_TOKEN=your_github_token_optional
```

## Usage

### Interactive Mode
```bash
python engineering_intelligence.py
```

### Command Line (Recommended)
```bash
python run_analysis.py https://github.com/owner/repository
```

## Output

- `engineering_report.pdf` - Professional PDF report
- `engineering_report.txt` - Text version

## Features

- Fetches commits, files, and contributors from GitHub
- AI-powered analysis of code patterns
- Identifies high-churn files and hotspots
- Calculates bus factor (key person dependency)
- Multi-level risk assessment (High/Medium/Low)
- Numerical health scoring (0-100)
- CEO-friendly business reports
- Professional PDF generation

## Requirements

- Python 3.8+
- Google Gemini API key
- GitHub token (optional, for higher rate limits)

## Rate Limits

- Gemini Free Tier: 5 requests/minute
- GitHub (no token): 60 requests/hour
- GitHub (with token): 5000 requests/hour

## License

MIT
