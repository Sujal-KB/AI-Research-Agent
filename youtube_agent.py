from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.output_parsers import StrOutputParser
from typing import Literal,TypedDict,Annotated
from langchain_openai import ChatOpenAI
import os
import streamlit as st
from langchain_tavily import TavilySearch
from concurrent.futures import ThreadPoolExecutor
from langchain_community.tools.youtube.search import YouTubeSearchTool
from pydantic import BaseModel, Field
import ast
import operator

load_dotenv()
GITHUB_TOKEN=os.getenv('GITHUB_TOKEN')

search_tool = TavilySearch(
    max_results=10,
    topic="general",
    include_answer=False,
    include_raw_content=False,
    search_depth="basic"
)

generator_llm=ChatGroq(model='llama-3.3-70b-versatile')
optimizer_llm=ChatGroq(model='llama-3.3-70b-versatile')

evaluator_llm = ChatOpenAI(
    api_key=GITHUB_TOKEN,
    base_url="https://models.github.ai/inference",
    model="openai/gpt-4o-mini",
    temperature=0.7,
)

class YoutubeAgentState(TypedDict):
    topic: str
    youtube_urls: list[str]
    transcript: str
    final_report: str

    evaluation: Literal["Approved", "Needs_Improvements"]
    feedback: str

    iterations: int
    max_iterations: int

    feedback_history: Annotated[list[str], operator.add]
    report_history: Annotated[list[str], operator.add]


def get_video_transcript(state: YoutubeAgentState):
    with st.spinner("Fetching Videos..."):
        def search_videos(query):
            try:
                tool = YouTubeSearchTool()
                result = tool.run(f"{query},2")
                return ast.literal_eval(result)
            except Exception as e:
                print(f"Search failed for {query}: {e}")
                return []

        def get_video_id(url):
            try:
                video_id = url.split("v=")[1]
                if "&" in video_id:
                    video_id = video_id.split("&")[0]
                return video_id
            except Exception:
                return None

        def fetch_transcript(url):
            try:
                video_id = get_video_id(url)
                if not video_id:
                    return ""
                transcript = YouTubeTranscriptApi().fetch(
                    video_id,
                    languages=["en"]
                )
                return " ".join(
                        chunk.text
                        for chunk in transcript
                    )
            except Exception as e:
                    print(
                        f"Transcript fetch failed for {url}: {e}"
                    )
            return ""
        search_queries = [
            state["topic"],
            f"{state['topic']} tutorial",
            f"{state['topic']} explained"
        ]
        with ThreadPoolExecutor(max_workers=3) as executor:
            search_results = list(
                executor.map(
                    search_videos,
                    search_queries
                )
            )
        all_urls = []
        for result in search_results:
            all_urls.extend(result)
        unique_urls = list(
            dict.fromkeys(all_urls)
        )
        unique_urls = unique_urls[:2]
        if not unique_urls:
            return {
                "transcript": "",
                "youtube_urls": []
            }
        with ThreadPoolExecutor(
            max_workers=min(len(unique_urls),3)
        ) as executor:
            transcripts = list(
                executor.map(
                    fetch_transcript,
                    unique_urls
                )
            )
        final_transcript = "\n\n".join(
            t for t in transcripts if t
        )
        return {
            "transcript": final_transcript,
            "youtube_urls": unique_urls
        }

def yt_report_generator(state:YoutubeAgentState):
  with st.spinner("Generating Report..."):
    prompt=PromptTemplate(
        template="""
        You are a Senior Research Analyst and Technical Report Writer.

Analyze the provided content and generate a professional, detailed, and insight-driven report.

TOPIC:
{topic}

CONTENT:
{transcript}

## Objectives

* Extract the main ideas, concepts, arguments, and insights.
* Identify key findings, trends, methodologies, and recommendations.
* Convert informal or fragmented information into clear professional writing.
* Remove repetitions, filler content, advertisements, and irrelevant details.
* Base all conclusions on the provided content and avoid unsupported assumptions.

## Report Structure

# Title

# Executive Summary

# Introduction

# Key Concepts and Topics

# Detailed Analysis

* Core ideas
* Major arguments
* Supporting evidence
* Technical concepts or methodologies
* Benefits and limitations

# Key Findings and Insights

# Practical Applications

# Challenges and Limitations

# Future Trends and Implications

# Actionable Recommendations

# Conclusion

## Guidelines

* Write in a professional and analytical style.
* Focus on insight and knowledge extraction rather than simple summarization.
* Organize information logically using Markdown headings.
* For technical or educational content, explain concepts clearly.
* If information is unclear or incomplete, acknowledge uncertainty instead of inventing facts.

Generate only the final report.

        """,input_variables=['topic','transcript']
    )

    chain=prompt | generator_llm | StrOutputParser()
    report=chain.invoke({'topic':state['topic'],'transcript':state['transcript']})
  return {'final_report':report,'report_history':[report]}

class ReportEvaluation(BaseModel):
  evaluation:Literal['Approved','Needs_Improvements']=Field(...,description='Final evalution result')
  feedback:str=Field(...,description='Constructive feedback for the report')

structured_evaluator_llm=evaluator_llm.with_structured_output(ReportEvaluation)

def yt_evaluate_report(state: YoutubeAgentState):
    with st.spinner("Evaluating Report..."):
        prompt = PromptTemplate(
            template="""
You are a Senior Research Reviewer and Technical Content Evaluator.

Your task is to critically evaluate the quality of a report generated from YouTube transcript analysis.

TOPIC:
{topic}

REPORT:
{report}

Evaluate the report according to the following criteria:

### 1. Topic Relevance (15%)

- Does the report directly address the topic?
- Does it remain focused throughout?
- Is irrelevant information avoided?

### 2. Structural Completeness (15%)

Verify that the report contains:

- Title
- Executive Summary
- Introduction
- Key Concepts and Topics
- Detailed Analysis
- Key Findings and Insights
- Practical Applications
- Challenges and Limitations
- Future Trends and Implications
- Actionable Recommendations
- Conclusion

Identify missing or weak sections.

### 3. Coverage and Comprehensiveness (15%)

- Does the report cover the major concepts discussed?
- Are key ideas sufficiently explored?
- Are important aspects omitted?

### 4. Analytical Depth (20%)

- Does the report go beyond summarization?
- Does it provide insights and interpretation?
- Are implications and significance discussed?
- Does it demonstrate critical thinking?

### 5. Faithfulness to Source Content (15%)

- Are conclusions grounded in the transcript?
- Are unsupported assumptions avoided?
- Are hallucinations absent?
- Is uncertainty acknowledged when information is incomplete?

### 6. Information Synthesis (10%)

- Does the report synthesize information effectively?
- Does it connect ideas logically?
- Does it demonstrate understanding rather than simple extraction?

### 7. Clarity and Readability (5%)

- Is the report professional and easy to read?
- Are transitions smooth?
- Is the organization logical?

### 8. Conciseness and Redundancy (5%)

- Is repetition minimized?
- Is the report appropriately detailed?
- Is unnecessary filler removed?

AUTO-REJECT CONDITIONS:

Automatically assign "Needs_Improvements" if ANY of the following occur:

- Major required sections are missing.
- The report is mostly summary with little analysis.
- Important concepts are omitted.
- Unsupported claims or hallucinations are present.
- The report is repetitive.
- The report lacks actionable recommendations.
- The report lacks meaningful insights.
- The report is significantly shallow or incomplete.

APPROVAL CRITERIA:

Assign "Approved" only if:

- The report is comprehensive.
- The report demonstrates strong analytical depth.
- Required sections are present and well developed.
- Information remains faithful to the transcript.
- Valuable insights and recommendations are provided.
- The report is professional and publication-ready.

Otherwise assign:
"Needs_Improvements"

Return ONLY the following format:

evaluation:
"Approved" OR "Needs_Improvements"

feedback:
Provide detailed feedback including:

1. Major strengths.
2. Missing or weak sections.
3. Coverage gaps.
4. Analytical weaknesses.
5. Structural issues.
6. Faithfulness concerns.
7. Specific improvements required for approval.

Do not provide scores.
Do not rewrite the report.
Only provide the final evaluation and feedback.
""",
            input_variables=["topic", "report"]
        )
        chain = prompt | structured_evaluator_llm
        response = chain.invoke(
            {
                "topic": state["topic"],
                "report": state["final_report"]
            }
        )
    return {
        "evaluation": response.evaluation,
        "feedback": response.feedback,
        "feedback_history": [response.feedback]
    }

def yt_optimize_report(state: YoutubeAgentState):
    with st.spinner("Optimizing Report..."):
        optimization_prompt = PromptTemplate(
            template="""
You are a Senior Technical Research Report Revision Specialist.

Your task is to improve a YouTube-transcript-based research report using evaluator feedback.

TOPIC:
{topic}

ORIGINAL REPORT:
{report}

EVALUATOR FEEDBACK:
{feedback}

Your objective is to revise the report so that it addresses every issue mentioned in the feedback.

Requirements:

- Preserve valuable information from the original report.
- Improve weak sections.
- Expand missing concepts where appropriate.
- Increase analytical depth.
- Improve clarity and structure.
- Remove redundancy.
- Improve recommendations and conclusions.
- Remain faithful to the transcript-derived content.
- Do not invent facts.
- Do not hallucinate statistics or references.
- Produce a professional publication-quality report.

Required Sections:

# Title

# Executive Summary

# Introduction

# Key Concepts and Topics

# Detailed Analysis

# Key Findings and Insights

# Practical Applications

# Challenges and Limitations

# Future Trends and Implications

# Actionable Recommendations

# Conclusion

Return ONLY the improved report.
""",
            input_variables=[
                "topic",
                "report",
                "feedback"
            ]
        )
        chain = (
            optimization_prompt
            | optimizer_llm
            | StrOutputParser()
        )
        optimized_report = chain.invoke(
            {
                "topic": state["topic"],
                "report": state["final_report"],
                "feedback": state["feedback"]
            }
        )

    iteration = state["iterations"] + 1
    return {
        "final_report": optimized_report,
        "iterations": iteration,
        "report_history": [optimized_report]
    }

def route_evaluation(state: YoutubeAgentState):
    if (
        state["evaluation"] == "Approved"
        or state["iterations"] >= state["max_iterations"]
    ):
        return "Approved"
    return "Needs_Improvements"