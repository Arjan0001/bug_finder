# Quick Usage Guide

## Run Analysis

```bash
python run_analysis.py https://github.com/owner/repository
```

## Examples

```bash
# Analyze Django
python run_analysis.py https://github.com/django/django

# Analyze React
python run_analysis.py https://github.com/facebook/react

# Analyze LangGraph
python run_analysis.py https://github.com/langchain-ai/langgraph
```

## Output Files

After running, you'll get:
- `engineering_report.pdf` - Professional formatted report
- `engineering_report.txt` - Plain text version

## Troubleshooting

### GitHub Rate Limit
Add token to `.env`:
```
GITHUB_TOKEN=your_token_here
```

### Gemini Rate Limit
Wait 30-60 seconds between runs (free tier: 5 requests/minute)

### Get GitHub Token
1. Go to https://github.com/settings/tokens
2. Generate new token (classic)
3. Select `repo` scope
4. Copy token to `.env`
