import os
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from dotenv import load_dotenv
from agents.content_agents import run_content_crew

load_dotenv()


def get_secret_value(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(key, default))
    except StreamlitSecretNotFoundError:
        return default


st.set_page_config(
    page_title="AI Content Studio",
    page_icon="✦",
    layout="wide",
)

st.title("✦ AI Content Studio")
st.caption("Research. Create. Review. — Powered by CrewAI, OpenAI & Streamlit")

with st.sidebar:
    st.header("AI Team")
    st.markdown("- 🔎 **Research Agent:** Facts & insights")
    st.markdown("- 📋 **Content Strategist:** Outline & audience")
    st.markdown("- ✍️ **Content Writer:** Structured article")
    st.markdown("- ✅ **Content Reviewer:** Quality & polish")
    st.divider()
    api_ready = bool(get_secret_value("OPENAI_API_KEY"))
    st.write("OpenAI Status:", "🟢 Ready" if api_ready else "🟡 Add OPENAI_API_KEY")

topic = st.text_area(
    "Enter Your Research Topic",
    placeholder="e.g. Impact of Artificial Intelligence in Healthcare",
    height=110,
)

if st.button("Generate Article →", type="primary"):
    if len(topic.strip()) < 3:
        st.warning("Please enter a valid topic (at least 3 characters).")
    else:
        for key in ("OPENAI_API_KEY", "OPENAI_MODEL", "SERPER_API_KEY"):
            val = get_secret_value(key)
            if val and key not in os.environ:
                os.environ[key] = val

        try:
            with st.spinner(
                "AI agents are working... (Researching → Planning → Writing → Reviewing)"
            ):
                report = run_content_crew(topic)

            st.success("Article ready!")
            st.markdown("### Generated Content Report")
            st.markdown(report)
            st.download_button(
                label="Download Report (.md)",
                data=report,
                file_name="AI_Content_Report.md",
                mime="text/markdown",
            )
        except Exception as exc:
            st.error(f"Generation failed: {exc}")