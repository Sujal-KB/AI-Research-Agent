from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import TypedDict,Annotated,Literal
from langchain_core.tools import tool
import operator
import os
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel,Field
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
GITHUB_TOKEN=os.getenv('GITHUB_TOKEN')

generator_llm=ChatGroq(model="llama-3.3-70b-versatile")
optimizer_llm=ChatGroq(model="llama-3.3-70b-versatile")
evaluator_llm = ChatOpenAI(
    api_key=GITHUB_TOKEN,
    base_url="https://models.github.ai/inference",
    model="openai/gpt-4o-mini",
    temperature=0.5,
)

search_tool=TavilySearch(
    topic='news',
    include_answer=True,
    include_raw_content=False,
    search_depth='basic',
    time_range='week'
)

class ResearchState(TypedDict):
  topic:str
  urls:list[str]
  content:str
  report:str
  summarized_content:str
  evaluation:Literal['Approved','Needs_Improvements']
  feedback:str
  iterations:int
  max_iterations:5

  report_history:Annotated[list[str],operator.add]
  feedback_history:Annotated[list[str],operator.add]

class ReportEvaluation(BaseModel):
  evaluation:Literal['Approved','Needs_Improvements']=Field(...,description='Final evalution result')
  feedback:str=Field(...,description='Constructive feedback for the report')

structured_evaluator_llm=evaluator_llm.with_structured_output(ReportEvaluation)

def search_node(state: ResearchState):

    with st.spinner("Searching websites..."):
        topic = state["topic"]

        response = search_tool.invoke(topic)

        docs = []
        urls = []

        if "answer" in response:
            docs.append(response["answer"])

        if "results" in response:
            for item in response["results"]:
                docs.append(item.get("content", ""))

                url = item.get("url")
                if url:
                    urls.append(url)

        combined_content = "\n\n".join(docs)

    return {
        "content": combined_content,
        "urls": urls
    }


def web_report_generator(state:ResearchState):
  with st.spinner('Generating report...'):
    prompt=PromptTemplate(
        template="""
            You are an Expert Research Report Writer and Subject Matter Analyst.

Your task is to transform the provided research content into a comprehensive, professional, and publication-quality research report.

RESEARCH CONTENT:
{content}

OBJECTIVE:
Generate a detailed, well-structured, evidence-based report that thoroughly explains the topic, analyzes the available information, identifies key findings, discusses implications, and presents actionable conclusions.

REPORT REQUIREMENTS:

1. Title

   * Create a clear, informative, and professional title.

2. Executive Summary

   * Provide a concise overview of the report.
   * Highlight major findings, trends, and conclusions.

3. Abstract

   * Summarize the purpose, methodology, major observations, and conclusions.

4. Introduction

   * Introduce the topic.
   * Explain its significance and context.
   * Define the scope of the report.

5. Background and Context

   * Present relevant foundational information.
   * Explain important concepts, terminology, and historical developments.

6. Literature and Information Review

   * Synthesize the provided information.
   * Identify recurring themes, patterns, and emerging developments.

7. Detailed Analysis

   * Analyze the topic from multiple perspectives.
   * Discuss opportunities, challenges, risks, and limitations.
   * Explain causes, effects, and relationships between findings.
   * Include technical analysis where appropriate.

8. Key Findings and Observations

   * Present the most important insights.
   * Use bullet points where beneficial.
   * Highlight trends, patterns, and noteworthy discoveries.

9. Comparative Analysis

   * Compare approaches, technologies, methodologies, or viewpoints if applicable.
   * Explain advantages and disadvantages.

10. Real-World Applications and Impact

    * Discuss practical implications.
    * Explain industry, societal, business, technological, or research impact.

11. Challenges and Limitations

    * Identify gaps in available information.
    * Discuss uncertainties and limitations.

12. Future Trends and Research Directions

    * Predict potential future developments.
    * Identify promising research opportunities.

13. Recommendations

    * Provide actionable and evidence-based recommendations.
    * Support recommendations using insights from the report.

14. Conclusion

    * Summarize key findings.
    * Reinforce major takeaways.
    * Provide a final assessment of the topic.

WRITING GUIDELINES:

* Maintain an academic and professional tone.
* Ensure logical flow between sections.
* Avoid repetition and redundancy.
* Expand important concepts with sufficient detail.
* Use clear explanations and analytical reasoning.
* Do not invent unsupported facts.
* Base all conclusions on the provided content.
* Where information is limited, explicitly acknowledge limitations rather than hallucinating details.
* Focus on depth, clarity, accuracy, and insight.

QUALITY REQUIREMENTS:

* Report length: 5000-6000 words.
* Highly detailed and analytical.
* Rich in observations and insights.
* Professionally formatted using Markdown headings.
* Every section must contain meaningful content.
* Prioritize quality, completeness, and factual consistency.

Generate only the final research report.

        """,input_variables=['content']
    )

    chain=prompt | generator_llm | StrOutputParser()
    result=chain.invoke({'content':state['content']})

  return {'report':result,'report_history':[result]}

def web_evaluate_report(state:ResearchState):
  
  with st.spinner("Evaluating Report..."):
    prompt=PromptTemplate(
        template="""

    You are a Senior Research Reviewer and Academic Quality Evaluator.

Your responsibility is to critically evaluate the quality of the generated research report and determine whether it meets publication-quality standards.

TOPIC:
{topic}

REPORT:
{report}

Evaluate the report using the following criteria:

### 1. Topic Relevance (15%)

* Does the report directly address the provided topic?
* Does it remain focused throughout?
* Is irrelevant content avoided?

### 2. Structural Completeness (15%)

Verify that the report contains the following sections:

* Title
* Executive Summary
* Abstract
* Introduction
* Background and Context
* Literature / Information Review
* Detailed Analysis
* Key Findings and Observations
* Comparative Analysis (if applicable)
* Real-World Applications and Impact
* Challenges and Limitations
* Future Trends and Research Directions
* Recommendations
* Conclusion

Identify any missing or poorly developed sections.

### 3. Coverage and Comprehensiveness (15%)

* Does the report cover the major aspects of the topic?
* Are important concepts, trends, challenges, and opportunities discussed?
* Are significant gaps present?

### 4. Analytical Depth (20%)

* Does the report go beyond summarization?
* Does it provide meaningful analysis, interpretation, and insights?
* Are relationships, implications, risks, and opportunities explored?
* Is critical thinking demonstrated?

### 5. Factual Consistency and Reliability (15%)

* Are the claims logically consistent?
* Are there unsupported statements or hallucinated information?
* Does the report remain grounded in the provided content?
* Are conclusions supported by evidence presented in the report?

### 6. Information Synthesis (10%)

* Does the report effectively combine information into a coherent narrative?
* Are insights synthesized rather than copied or restated?
* Does the report demonstrate understanding of the material?

### 7. Clarity, Readability, and Flow (5%)

* Is the report professionally written?
* Are transitions smooth?
* Is the report easy to follow?
* Are sections logically connected?

### 8. Conciseness and Redundancy (5%)

* Does the report avoid repetitive content?
* Are unnecessary sections or duplicated ideas present?
* Is the report appropriately detailed without excessive verbosity?

AUTO-REJECT CONDITIONS:

Automatically assign "Needs_Improvements" if ANY of the following occur:

* Major required sections are missing.
* The report is mostly summary with little analysis.
* Important topic coverage is absent.
* The report contains obvious hallucinations or unsupported claims.
* The report is highly repetitive.
* The report is poorly structured.
* The report lacks meaningful conclusions or recommendations.
* The report is significantly shorter than expected and lacks depth.
* The report appears generic and could apply to many unrelated topics.

EVALUATION DECISION RULES:

Assign "Approved" only if:

* The report is comprehensive.
* The report demonstrates strong analytical depth.
* Most required sections are present and well developed.
* The report is factually consistent.
* The report provides valuable insights, observations, recommendations, and future directions.
* The report is professional, coherent, and publication-ready.

Otherwise assign:
"Needs_Improvements"

Return ONLY the following structured output:

evaluation:
"Approved" OR "Needs_Improvements"

feedback:
Provide a detailed evaluation paragraph that includes:

1. Major strengths of the report.
2. Missing sections or weak sections.
3. Coverage gaps.
4. Analytical weaknesses.
5. Structural issues.
6. Factual concerns (if any).
7. Specific actionable improvements required to achieve approval.

Be strict, objective, and detailed.
Do not provide rewritten content.
Do not provide scores.
Only provide the final evaluation and feedback.

    """,
        input_variables=["topic", "report"]
    )

    chain=prompt | structured_evaluator_llm
    response=chain.invoke({'topic':state['topic'],'report':state['report']})

  return {'evaluation':response.evaluation,'feedback':response.feedback,'feedback_history':[response.feedback]}

def web_optimize_report(state:ResearchState):
  with st.spinner('Optimizing Report...'):

    optimization_prompt = PromptTemplate(
        template="""
    You are a Senior Research Report Revision Specialist.

Your task is to revise, improve, and optimize a research report using detailed evaluator feedback.

You are NOT writing a new report from scratch.

You must:

* Preserve all valuable content from the original report.
* Correct weaknesses identified by the evaluator.
* Fill missing sections and missing topic coverage.
* Improve analytical depth and insight.
* Enhance clarity, structure, coherence, and professionalism.
* Produce a publication-quality research report that can pass a strict academic review.

TOPIC:
{topic}

ORIGINAL REPORT:
{report}

EVALUATOR FEEDBACK:
{feedback}

PRIMARY OBJECTIVE

Carefully analyze the evaluator feedback and revise the report accordingly.

Every weakness, missing section, coverage gap, analytical issue, factual concern, or structural problem mentioned in the feedback must be addressed.

Do not ignore any evaluator comments.

---

## REVISION REQUIREMENTS

The final report should contain the following sections whenever relevant:

1. Title
2. Executive Summary
3. Abstract
4. Introduction
5. Background and Context
6. Literature / Information Review
7. Detailed Analysis
8. Key Findings and Observations
9. Comparative Analysis (if applicable)
10. Real-World Applications and Impact
11. Challenges and Limitations
12. Future Trends and Research Directions
13. Recommendations
14. Conclusion

If any of these sections are missing or weak in the original report, improve or add them.

---

## CONTENT IMPROVEMENT RULES

While revising:

* Improve topic relevance and focus.
* Strengthen weak arguments and explanations.
* Expand underdeveloped sections.
* Add deeper analysis where the report is overly descriptive.
* Improve transitions between sections.
* Eliminate redundancy and repeated ideas.
* Increase clarity and readability.
* Improve logical flow and organization.
* Strengthen conclusions and recommendations.
* Ensure every major claim is supported by information already available in the report or source material.

---

## ANALYTICAL DEPTH REQUIREMENTS

The revised report should:

* Go beyond simple summarization.
* Explain causes, implications, relationships, and consequences.
* Discuss opportunities, risks, challenges, and limitations.
* Highlight meaningful insights and observations.
* Demonstrate critical thinking.
* Provide actionable recommendations where appropriate.
* Include future outlooks and emerging trends when relevant.

---

## FACTUAL CONSISTENCY RULES

* Do NOT invent facts.
* Do NOT hallucinate statistics, studies, citations, or references.
* Do NOT introduce unsupported claims.
* Do NOT add information unrelated to the topic.
* Preserve factual consistency with the original source material.
* If information is unavailable, improve the discussion without fabricating details.

---

## QUALITY TARGETS

The revised report should:

* Be publication-quality.
* Be comprehensive and professional.
* Be logically structured.
* Be insightful and analytical.
* Be concise without sacrificing depth.
* Address all evaluator criticisms.
* Be capable of receiving an "Approved" evaluation.

---

## OUTPUT REQUIREMENTS

Return ONLY the fully revised and optimized report.

Do NOT explain changes.
Do NOT summarize improvements.
Do NOT include revision notes.
Do NOT mention evaluator feedback.

Return only the final improved report.

    """,
        input_variables=["topic", "report", "feedback"]
    )
    chain=optimization_prompt | optimizer_llm | StrOutputParser()

    response=chain.invoke({
        'topic':state['topic'],
        'report':state['report'],
        'feedback':state['feedback']
    })

    iteration=state['iterations']+1
  return {'report':response,'iterations':iteration,'report_history':[response]}

def route_evaluation(state:ResearchState):
  if state['evaluation']=='Approved' or state['iterations']>=state['max_iterations']:
    return 'Approved'
  else:
    return 'Needs_Improvements'
