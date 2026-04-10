"""
Predictive Engineering Intelligence Platform
Multi-Agent System using LangGraph
"""

import os
import json
import requests
from typing import Dict, List, TypedDict, Any
from datetime import datetime
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

# Load environment variables
load_dotenv()

# ============================================================================
# SHARED STATE DEFINITION
# ============================================================================

class EngineeringState(TypedDict):
    """Shared state passed between all agents"""
    repo_url: str
    commits: List[Dict]
    files: List[Dict]
    contributors: List[Dict]
    analysis: Dict
    risks: Dict
    scores: Dict
    report: str


# ============================================================================
# LLM HELPER
# ============================================================================

def call_llm(prompt: str, temperature: float = 0.7) -> str:
    """
    Reusable LLM caller with error handling (using Google Gemini)
    """
    try:
        # Use the direct Google Generative AI SDK (more reliable)
        import google.generativeai as genai
        
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
            )
        )
        return response.text
    except Exception as e:
        print(f"❌ LLM Error: {e}")
        return json.dumps({"error": str(e)})


# ============================================================================
# AGENT 1: DATA AGENT
# ============================================================================

def data_agent(state: EngineeringState) -> EngineeringState:
    """
    Fetches repository data from GitHub API
    - Commits (last 100)
    - Files with change frequency
    - Contributors
    """
    print("\n🔍 DATA AGENT: Fetching repository data...")
    
    repo_url = state["repo_url"]
    
    # Extract owner and repo from URL
    try:
        parts = repo_url.rstrip("/").split("/")
        owner = parts[-2]
        repo = parts[-1]
        print(f"   Repository: {owner}/{repo}")
    except Exception as e:
        print(f"❌ Invalid GitHub URL: {e}")
        return state
    
    # GitHub API headers
    headers = {}
    github_token = os.getenv("GITHUB_TOKEN")
    if github_token:
        headers["Authorization"] = f"token {github_token}"
    
    base_url = f"https://api.github.com/repos/{owner}/{repo}"
    
    # Fetch commits
    try:
        print("   Fetching commits...")
        commits_response = requests.get(
            f"{base_url}/commits",
            headers=headers,
            params={"per_page": 100}
        )
        commits_response.raise_for_status()
        commits_data = commits_response.json()
        
        commits = [
            {
                "sha": c["sha"][:7],
                "author": c["commit"]["author"]["name"],
                "date": c["commit"]["author"]["date"],
                "message": c["commit"]["message"][:100],
                "files_changed": len(c.get("files", []))
            }
            for c in commits_data
        ]
        print(f"   ✓ Fetched {len(commits)} commits")
    except Exception as e:
        print(f"❌ Error fetching commits: {e}")
        commits = []
    
    # Fetch contributors
    try:
        print("   Fetching contributors...")
        contributors_response = requests.get(
            f"{base_url}/contributors",
            headers=headers,
            params={"per_page": 50}
        )
        contributors_response.raise_for_status()
        contributors_data = contributors_response.json()
        
        contributors = [
            {
                "login": c["login"],
                "contributions": c["contributions"]
            }
            for c in contributors_data
        ]
        print(f"   ✓ Fetched {len(contributors)} contributors")
    except Exception as e:
        print(f"❌ Error fetching contributors: {e}")
        contributors = []
    
    # Analyze file changes from commits
    try:
        print("   Analyzing file changes...")
        file_changes = {}
        
        for commit in commits_data[:50]:  # Analyze detailed data for last 50
            commit_detail = requests.get(commit["url"], headers=headers)
            if commit_detail.status_code == 200:
                commit_files = commit_detail.json().get("files", [])
                for f in commit_files:
                    filename = f["filename"]
                    if filename not in file_changes:
                        file_changes[filename] = {
                            "filename": filename,
                            "changes": 0,
                            "additions": 0,
                            "deletions": 0
                        }
                    file_changes[filename]["changes"] += 1
                    file_changes[filename]["additions"] += f.get("additions", 0)
                    file_changes[filename]["deletions"] += f.get("deletions", 0)
        
        files = sorted(
            file_changes.values(),
            key=lambda x: x["changes"],
            reverse=True
        )[:30]  # Top 30 most changed files
        
        print(f"   ✓ Analyzed {len(files)} files")
    except Exception as e:
        print(f"❌ Error analyzing files: {e}")
        files = []
    
    # Update state
    state["commits"] = commits
    state["files"] = files
    state["contributors"] = contributors
    
    print("✅ DATA AGENT: Complete\n")
    return state


# ============================================================================
# AGENT 2: ANALYSIS AGENT
# ============================================================================

def analysis_agent(state: EngineeringState) -> EngineeringState:
    """
    Uses LLM to analyze repository data and identify patterns
    - High churn files
    - Hotspots
    - Bus factor
    - Unstable modules
    """
    print("\n🧠 ANALYSIS AGENT: Analyzing repository patterns...")
    
    commits = state["commits"]
    files = state["files"]
    contributors = state["contributors"]
    
    # Build analysis prompt
    prompt = f"""
You are a senior engineering analyst. Analyze this GitHub repository data and provide insights.

COMMITS DATA ({len(commits)} commits):
{json.dumps(commits[:20], indent=2)}

FILES DATA (Top changed files):
{json.dumps(files[:15], indent=2)}

CONTRIBUTORS DATA ({len(contributors)} contributors):
{json.dumps(contributors[:10], indent=2)}

ANALYSIS TASKS:
1. Identify HIGH CHURN FILES (files changed frequently)
2. Identify HOTSPOTS (files with many additions/deletions)
3. Calculate BUS FACTOR (how many key contributors? Risk if they leave?)
4. Identify UNSTABLE MODULES (files that change together frequently)
5. Provide engineering insights

Return ONLY valid JSON in this exact format:
{{
  "high_churn_files": ["file1.py", "file2.js"],
  "unstable_modules": ["module1", "module2"],
  "hotspots": ["critical_file.py"],
  "bus_factor": 2,
  "insights": [
    "Insight 1",
    "Insight 2"
  ]
}}
"""
    
    try:
        llm_response = call_llm(prompt, temperature=0.3)
        
        # Parse JSON response
        # Clean response if wrapped in markdown
        if "```json" in llm_response:
            llm_response = llm_response.split("```json")[1].split("```")[0].strip()
        elif "```" in llm_response:
            llm_response = llm_response.split("```")[1].split("```")[0].strip()
        
        analysis = json.loads(llm_response)
        print(f"   ✓ Bus Factor: {analysis.get('bus_factor', 'N/A')}")
        print(f"   ✓ High Churn Files: {len(analysis.get('high_churn_files', []))}")
        print(f"   ✓ Hotspots: {len(analysis.get('hotspots', []))}")
        
    except json.JSONDecodeError as e:
        print(f"❌ JSON Parse Error: {e}")
        print(f"   Raw response: {llm_response[:200]}")
        analysis = {
            "high_churn_files": [f["filename"] for f in files[:5]],
            "unstable_modules": [],
            "hotspots": [f["filename"] for f in files[:3]],
            "bus_factor": max(1, len(contributors) // 3),
            "insights": ["Fallback analysis due to LLM error"]
        }
    except Exception as e:
        print(f"❌ Analysis Error: {e}")
        analysis = {
            "high_churn_files": [],
            "unstable_modules": [],
            "hotspots": [],
            "bus_factor": 1,
            "insights": ["Error during analysis"]
        }
    
    state["analysis"] = analysis
    print("✅ ANALYSIS AGENT: Complete\n")
    return state


# ============================================================================
# AGENT 3: RISK AGENT
# ============================================================================

def risk_agent(state: EngineeringState) -> EngineeringState:
    """
    Evaluates risks based on analysis
    - High risk: High churn + low contributors
    - Medium risk: Moderate activity
    - Low risk: Stable files
    """
    print("\n⚠️  RISK AGENT: Evaluating engineering risks...")
    
    analysis = state["analysis"]
    files = state["files"]
    contributors = state["contributors"]
    
    # Build risk evaluation prompt
    prompt = f"""
You are a risk assessment expert for software engineering teams.

ANALYSIS DATA:
{json.dumps(analysis, indent=2)}

FILE CHANGE DATA:
{json.dumps(files[:10], indent=2)}

CONTRIBUTORS: {len(contributors)} total contributors
BUS FACTOR: {analysis.get('bus_factor', 1)}

RISK RULES:
- HIGH RISK: High churn files + low bus factor, frequent commits to same files, critical hotspots
- MEDIUM RISK: Moderate activity, some churn but manageable
- LOW RISK: Stable files, good contributor distribution

Evaluate and categorize risks. Return ONLY valid JSON:
{{
  "high_risk": [
    {{"item": "file.py", "reason": "High churn with low contributors"}}
  ],
  "medium_risk": [
    {{"item": "module.js", "reason": "Moderate churn"}}
  ],
  "low_risk": [
    {{"item": "config.yaml", "reason": "Stable file"}}
  ],
  "reasoning": [
    "Overall risk assessment point 1",
    "Overall risk assessment point 2"
  ]
}}
"""
    
    try:
        llm_response = call_llm(prompt, temperature=0.4)
        
        # Clean and parse JSON
        if "```json" in llm_response:
            llm_response = llm_response.split("```json")[1].split("```")[0].strip()
        elif "```" in llm_response:
            llm_response = llm_response.split("```")[1].split("```")[0].strip()
        
        risks = json.loads(llm_response)
        print(f"   ✓ High Risk Items: {len(risks.get('high_risk', []))}")
        print(f"   ✓ Medium Risk Items: {len(risks.get('medium_risk', []))}")
        print(f"   ✓ Low Risk Items: {len(risks.get('low_risk', []))}")
        
    except Exception as e:
        print(f"❌ Risk Evaluation Error: {e}")
        # Fallback risk assessment
        high_churn = analysis.get("high_churn_files", [])
        hotspots = analysis.get("hotspots", [])
        
        risks = {
            "high_risk": [
                {"item": f, "reason": "High churn file"}
                for f in high_churn[:3]
            ],
            "medium_risk": [
                {"item": f, "reason": "Hotspot"}
                for f in hotspots[:3]
            ],
            "low_risk": [],
            "reasoning": [
                f"Bus factor is {analysis.get('bus_factor', 1)}",
                "Fallback risk assessment applied"
            ]
        }
    
    state["risks"] = risks
    print("✅ RISK AGENT: Complete\n")
    return state


# ============================================================================
# AGENT 4: SCORING AGENT
# ============================================================================

def scoring_agent(state: EngineeringState) -> EngineeringState:
    """
    Converts risks into numerical scores (0-100)
    - Deducts points based on risk severity
    """
    print("\n📊 SCORING AGENT: Calculating risk scores...")
    
    risks = state["risks"]
    files = state["files"]
    
    # Start with perfect score
    overall_score = 100
    
    # Deduct points for risks
    high_risk_count = len(risks.get("high_risk", []))
    medium_risk_count = len(risks.get("medium_risk", []))
    
    overall_score -= high_risk_count * 10  # -10 per high risk
    overall_score -= medium_risk_count * 5  # -5 per medium risk
    
    # Ensure score stays in valid range
    overall_score = max(0, min(100, overall_score))
    
    # Calculate module scores
    module_scores = []
    
    # Score high risk items
    for risk_item in risks.get("high_risk", [])[:10]:
        module_scores.append({
            "module": risk_item.get("item", "unknown"),
            "score": 40,
            "risk_level": "HIGH"
        })
    
    # Score medium risk items
    for risk_item in risks.get("medium_risk", [])[:10]:
        module_scores.append({
            "module": risk_item.get("item", "unknown"),
            "score": 65,
            "risk_level": "MEDIUM"
        })
    
    # Score low risk items
    for risk_item in risks.get("low_risk", [])[:5]:
        module_scores.append({
            "module": risk_item.get("item", "unknown"),
            "score": 85,
            "risk_level": "LOW"
        })
    
    scores = {
        "overall_score": overall_score,
        "module_scores": module_scores,
        "risk_summary": {
            "high_risk_count": high_risk_count,
            "medium_risk_count": medium_risk_count,
            "low_risk_count": len(risks.get("low_risk", []))
        }
    }
    
    state["scores"] = scores
    print(f"   ✓ Overall Score: {overall_score}/100")
    print(f"   ✓ Modules Scored: {len(module_scores)}")
    print("✅ SCORING AGENT: Complete\n")
    return state


# ============================================================================
# AGENT 5: REPORT AGENT
# ============================================================================

def report_agent(state: EngineeringState) -> EngineeringState:
    """
    Generates CEO-friendly business report
    - Explains technical risks in simple terms
    - Impact on cost, downtime, scalability
    - Actionable recommendations
    """
    print("\n📝 REPORT AGENT: Generating executive report...")
    
    repo_url = state["repo_url"]
    analysis = state["analysis"]
    risks = state["risks"]
    scores = state["scores"]
    
    # Build report generation prompt
    prompt = f"""
You are a technical consultant writing an executive report for a CEO.

REPOSITORY: {repo_url}
OVERALL SCORE: {scores['overall_score']}/100

ANALYSIS:
{json.dumps(analysis, indent=2)}

RISKS:
{json.dumps(risks, indent=2)}

SCORES:
{json.dumps(scores, indent=2)}

Write a CEO-friendly executive report that:
1. Explains the engineering health in SIMPLE, NON-TECHNICAL terms
2. Describes impact on:
   - Cost (maintenance, technical debt)
   - Downtime risk (system stability)
   - Scalability (ability to grow)
3. Provides 3-5 ACTIONABLE recommendations
4. Uses business language, not technical jargon

Format as a professional report with clear sections:
- Executive Summary
- Key Findings
- Business Impact
- Recommendations

Keep it concise (300-500 words).
"""
    
    try:
        report = call_llm(prompt, temperature=0.6)
        print("   ✓ Report generated successfully")
    except Exception as e:
        print(f"❌ Report Generation Error: {e}")
        report = f"""
EXECUTIVE SUMMARY:
The codebase analysis reveals {len(risks.get('high_risk', []))} high-priority concerns that require immediate attention. Overall health score: {scores['overall_score']}/100.

KEY FINDINGS:
- Bus Factor: {analysis.get('bus_factor', 'N/A')} (risk if key people leave)
- High-risk areas identified: {len(risks.get('high_risk', []))}
- Code stability: {'Good' if scores['overall_score'] > 70 else 'Needs Improvement'}
- Total commits analyzed: {len(state.get('commits', []))}
- Active contributors: {len(state.get('contributors', []))}

BUSINESS IMPACT:
Cost: Technical debt may increase maintenance costs if high-risk areas are not addressed.
Downtime Risk: Current stability appears {'acceptable' if scores['overall_score'] > 70 else 'concerning'}.
Scalability: Team size and code distribution will impact future growth capacity.

RECOMMENDATIONS:
1. Address high-risk files immediately to reduce technical debt
2. Improve code review processes and documentation
3. Distribute knowledge across team to reduce bus factor risk
4. Implement automated testing and monitoring
5. Consider refactoring frequently changed modules
"""
    
    state["report"] = report
    print("✅ REPORT AGENT: Complete\n")
    return state


# ============================================================================
# PDF GENERATION
# ============================================================================

def generate_pdf_report(state: EngineeringState, filename: str = "engineering_report.pdf"):
    """
    Generates a professional PDF report from the analysis
    """
    print("\n📄 Generating PDF report...")
    
    # Create PDF document
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18
    )
    
    # Container for the 'Flowable' objects
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1a1a1a'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=11,
        textColor=colors.HexColor('#333333'),
        spaceAfter=12,
        alignment=TA_JUSTIFY,
        leading=14
    )
    
    # Title
    elements.append(Paragraph("PREDICTIVE ENGINEERING INTELLIGENCE REPORT", title_style))
    elements.append(Spacer(1, 0.2*inch))
    
    # Metadata
    repo_url = state["repo_url"]
    date_str = datetime.now().strftime("%B %d, %Y")
    
    metadata = [
        ["Repository:", repo_url],
        ["Analysis Date:", date_str],
        ["Overall Score:", f"{state['scores']['overall_score']}/100"]
    ]
    
    metadata_table = Table(metadata, colWidths=[2*inch, 4*inch])
    metadata_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ecf0f1')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#2c3e50')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#bdc3c7'))
    ]))
    
    elements.append(metadata_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Score visualization
    score = state['scores']['overall_score']
    score_color = colors.green if score >= 70 else colors.orange if score >= 50 else colors.red
    
    score_data = [
        ["HEALTH SCORE", f"{score}/100"],
        ["Status", "Good" if score >= 70 else "Needs Attention" if score >= 50 else "Critical"]
    ]
    
    score_table = Table(score_data, colWidths=[3*inch, 3*inch])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), score_color),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('FONTSIZE', (0, 1), (-1, -1), 11),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), 2, colors.HexColor('#34495e'))
    ]))
    
    elements.append(score_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Main Report Content
    report_text = state["report"]
    
    # Split report into sections
    sections = report_text.split('\n\n')
    
    for section in sections:
        if section.strip():
            # Check if it's a heading (all caps or starts with specific keywords)
            if section.strip().isupper() or any(section.startswith(kw) for kw in ['EXECUTIVE', 'KEY', 'BUSINESS', 'RECOMMENDATIONS']):
                elements.append(Paragraph(section.strip(), heading_style))
            else:
                elements.append(Paragraph(section.strip(), body_style))
    
    elements.append(Spacer(1, 0.3*inch))
    
    # Statistics Summary
    elements.append(Paragraph("ANALYSIS STATISTICS", heading_style))
    
    stats_data = [
        ["Metric", "Value"],
        ["Commits Analyzed", str(len(state.get('commits', [])))],
        ["Files Tracked", str(len(state.get('files', [])))],
        ["Contributors", str(len(state.get('contributors', [])))],
        ["Bus Factor", str(state['analysis'].get('bus_factor', 'N/A'))],
        ["High Risk Items", str(len(state['risks'].get('high_risk', [])))],
        ["Medium Risk Items", str(len(state['risks'].get('medium_risk', [])))],
        ["Low Risk Items", str(len(state['risks'].get('low_risk', [])))]
    ]
    
    stats_table = Table(stats_data, colWidths=[3*inch, 3*inch])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#ecf0f1')]),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#bdc3c7'))
    ]))
    
    elements.append(stats_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # High Risk Items Detail (if any)
    if state['risks'].get('high_risk'):
        elements.append(Paragraph("HIGH RISK ITEMS", heading_style))
        
        for idx, risk in enumerate(state['risks']['high_risk'][:10], 1):
            risk_text = f"{idx}. <b>{risk.get('item', 'Unknown')}</b>: {risk.get('reason', 'No reason provided')}"
            elements.append(Paragraph(risk_text, body_style))
    
    # Footer
    elements.append(Spacer(1, 0.5*inch))
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.HexColor('#7f8c8d'),
        alignment=TA_CENTER
    )
    elements.append(Paragraph(
        f"Generated by Predictive Engineering Intelligence Platform | {date_str}",
        footer_style
    ))
    
    # Build PDF
    doc.build(elements)
    print(f"✅ PDF report saved to: {filename}")
    
    return filename


# ============================================================================
# LANGGRAPH WORKFLOW
# ============================================================================

def create_workflow() -> StateGraph:
    """
    Creates the LangGraph workflow with all agents
    """
    print("🔧 Building LangGraph workflow...")
    
    # Create graph
    workflow = StateGraph(EngineeringState)
    
    # Add nodes (agents)
    workflow.add_node("data", data_agent)
    workflow.add_node("analysis", analysis_agent)
    workflow.add_node("risk", risk_agent)
    workflow.add_node("scoring", scoring_agent)
    workflow.add_node("report", report_agent)
    
    # Define edges (pipeline flow)
    workflow.add_edge("data", "analysis")
    workflow.add_edge("analysis", "risk")
    workflow.add_edge("risk", "scoring")
    workflow.add_edge("scoring", "report")
    workflow.add_edge("report", END)
    
    # Set entry point
    workflow.set_entry_point("data")
    
    print("✅ Workflow built successfully\n")
    return workflow.compile()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function with manual repository input
    """
    print("=" * 70)
    print("🚀 PREDICTIVE ENGINEERING INTELLIGENCE PLATFORM")
    print("=" * 70)
    
    # Get repository URL from user
    print("\n📝 Enter the GitHub repository URL to analyze:")
    print("   Example: https://github.com/owner/repository")
    repo_url = input("\n🔗 Repository URL: ").strip()
    
    if not repo_url:
        print("❌ No repository URL provided. Exiting.")
        return
    
    # Validate URL format
    if not repo_url.startswith("https://github.com/"):
        print("❌ Invalid GitHub URL. Must start with https://github.com/")
        return
    
    # Create workflow
    app = create_workflow()
    
    # Initial state
    initial_state = {
        "repo_url": repo_url,
        "commits": [],
        "files": [],
        "contributors": [],
        "analysis": {},
        "risks": {},
        "scores": {},
        "report": ""
    }
    
    print(f"\n📦 Analyzing repository: {repo_url}\n")
    
    # Run workflow
    try:
        final_state = app.invoke(initial_state)
        
        # Display results
        print("=" * 70)
        print("📊 FINAL RESULTS")
        print("=" * 70)
        
        print(f"\n✅ Overall Score: {final_state['scores']['overall_score']}/100")
        print(f"\n📈 Analysis Summary:")
        print(f"   - Commits analyzed: {len(final_state['commits'])}")
        print(f"   - Files tracked: {len(final_state['files'])}")
        print(f"   - Contributors: {len(final_state['contributors'])}")
        print(f"   - Bus Factor: {final_state['analysis'].get('bus_factor', 'N/A')}")
        
        print(f"\n⚠️  Risk Summary:")
        print(f"   - High Risk: {len(final_state['risks'].get('high_risk', []))}")
        print(f"   - Medium Risk: {len(final_state['risks'].get('medium_risk', []))}")
        print(f"   - Low Risk: {len(final_state['risks'].get('low_risk', []))}")
        
        print(f"\n📝 EXECUTIVE REPORT:")
        print("-" * 70)
        print(final_state['report'])
        print("-" * 70)
        
        # Save text report
        with open("engineering_report.txt", "w", encoding='utf-8') as f:
            f.write(f"PREDICTIVE ENGINEERING INTELLIGENCE REPORT\n")
            f.write(f"Repository: {repo_url}\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%B %d, %Y')}\n")
            f.write(f"Overall Score: {final_state['scores']['overall_score']}/100\n\n")
            f.write("=" * 70 + "\n\n")
            f.write(final_state['report'])
        print("\n💾 Text report saved to: engineering_report.txt")
        
        # Generate PDF report
        pdf_filename = generate_pdf_report(final_state)
        print(f"📄 PDF report saved to: {pdf_filename}")
        
    except Exception as e:
        print(f"\n❌ WORKFLOW ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
