"""
Non-interactive runner for the engineering intelligence system
Usage: python run_analysis.py <github_repo_url>
"""

import sys
from engineering_intelligence import create_workflow, generate_pdf_report
from datetime import datetime

def run_analysis(repo_url: str):
    """
    Run analysis for a given repository URL
    """
    print("=" * 70)
    print("🚀 PREDICTIVE ENGINEERING INTELLIGENCE PLATFORM")
    print("=" * 70)
    
    # Validate URL format
    if not repo_url.startswith("https://github.com/"):
        print("❌ Invalid GitHub URL. Must start with https://github.com/")
        return
    
    # Create workflow
    print("\n🔧 Building LangGraph workflow...")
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
        
        print("\n✅ Analysis complete!")
        
    except Exception as e:
        print(f"\n❌ WORKFLOW ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_analysis.py <github_repo_url>")
        print("\nExample:")
        print("  python run_analysis.py https://github.com/langchain-ai/langgraph")
        sys.exit(1)
    
    repo_url = sys.argv[1]
    run_analysis(repo_url)
