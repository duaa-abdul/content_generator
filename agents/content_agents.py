import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv

load_dotenv()


def get_llm() -> LLM:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY missing hai. Please .env ya Streamlit Secrets mein set karein."
        )

    model_name = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini").strip()
    if not model_name.startswith("openai/"):
        model_name = f"openai/{model_name}"

    return LLM(
        model=model_name,
        api_key=api_key,
        temperature=0.3,
    )


def run_content_crew(topic: str) -> str:
    clean_topic = topic.strip()
    if len(clean_topic) < 3:
        raise ValueError("Topic kam az kam 3 characters ka hona chahiye.")

    llm = get_llm()
    search_tool = SerperDevTool() if os.getenv("SERPER_API_KEY") else None
    tools = [search_tool] if search_tool else []

    research_agent = Agent(
        role="Professional Research Analyst",
        goal=(
            "Research the topic {topic} and identify "
            "important facts, findings, benefits and challenges."
        ),
        backstory=(
            "You are an experienced research analyst "
            "who collects relevant information and "
            "organizes findings professionally."
        ),
        tools=tools,
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    strategist_agent = Agent(
        role="Senior Content Strategist",
        goal=(
            "Create a professional article outline "
            "and identify its target audience."
        ),
        backstory=(
            "You are an expert content strategist "
            "who converts research into meaningful "
            "and engaging content structures."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    writer_agent = Agent(
        role="Professional Content Writer",
        goal=(
            "Write a detailed, engaging and structured "
            "article using the research and outline."
        ),
        backstory=(
            "You are an experienced professional writer "
            "specialized in informative articles."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    reviewer_agent = Agent(
        role="Content Quality Reviewer",
        goal=(
            "Review the article for clarity, relevance, "
            "grammar, consistency and completeness."
        ),
        backstory=(
            "You are a professional editor who ensures "
            "content meets high quality standards."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    research_task = Task(
        description=(
            "Research the following topic: {topic}. "
            "Identify key findings, background, benefits, "
            "challenges, applications and future possibilities. "
            "Use the web search tool when available. "
            "Never invent statistics or sources. "
            "Clearly distinguish verified information "
            "from general analysis."
        ),
        expected_output=(
            "A detailed research report containing "
            "key findings, facts, benefits and challenges."
        ),
        agent=research_agent,
    )

    strategy_task = Task(
        description=(
            "Using the research report, create a professional "
            "article outline about {topic}. Include a title, "
            "introduction, main headings, subheadings, "
            "conclusion and target audience."
        ),
        expected_output=(
            "A complete article outline with target audience "
            "and logically organized sections."
        ),
        agent=strategist_agent,
        context=[research_task],
    )

    writing_task = Task(
        description=(
            "Write a complete professional article about {topic}. "
            "Follow the strategist's outline and use the research. "
            "Include an engaging introduction, detailed sections, "
            "examples and a conclusion. Do not invent citations."
        ),
        expected_output=(
            "A polished, informative article in Markdown format."
        ),
        agent=writer_agent,
        context=[research_task, strategy_task],
    )

    review_task = Task(
        description=(
            "Review the written article about {topic}. "
            "Check grammar, clarity, relevance, structure, "
            "repetition and unsupported claims. Correct problems "
            "and provide the final improved article. "
            "Include a quality review and improvement summary."
        ),
        expected_output=(
            "The final corrected article and a quality review "
            "with strengths and improvement suggestions."
        ),
        agent=reviewer_agent,
        context=[research_task, strategy_task, writing_task],
    )

    content_crew = Crew(
        agents=[research_agent, strategist_agent, writer_agent, reviewer_agent],
        tasks=[research_task, strategy_task, writing_task, review_task],
        process=Process.sequential,
        verbose=False,
    )

    result = content_crew.kickoff(inputs={"topic": clean_topic})
    return str(result)