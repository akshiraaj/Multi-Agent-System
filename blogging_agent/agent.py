import os
import datetime

from dotenv import load_dotenv
from google.adk.agents import Agent, LoopAgent
from google.adk.tools import AgentTool
from google.adk.tools.tool_context import ToolContext

load_dotenv()
MODEL = os.getenv("MODEL", "gemini-3.1-flash-lite")


def exit_loop(tool_context: ToolContext):
    """Call this once validation passes, to stop the review loop early."""
    tool_context.actions.escalate = True
    return {}


# --- SubAgent: Planner ---
blog_planner = Agent(
    name="blog_planner",
    model=MODEL,
    description="Creates a practical, skimmable outline in Markdown",
    instruction="""
    You are a technical content strategist. Produce a clear Markdown outline with:
    - Title
    - Short Intro
    - 4-6 main sections (each with 2-3 bullets)
    - Conclusion

    If codebase_context exists in state, weave in specific sections/snippets.
    If state 'outline_validation_result' contains "retry", revise the previous
    outline in state 'blog_outline' to fix the listed issues instead of
    starting over from scratch.
    Return only the outline in Markdown.
    """,
    output_key="blog_outline",
)

# --- Outline Validation Agent ---
outline_checker = Agent(
    name="OutlineValidationChecker",
    model=MODEL,
    description="Validates that the outline is usable and stops the loop once it passes",
    instruction="""
    Check the outline in state 'blog_outline'.
    If it has a title, intro, 4-6 sections, and a conclusion:
      - Call the `exit_loop` tool.
      - Respond exactly "ok".
    Otherwise respond exactly "retry" followed by a list of the missing pieces.
    """,
    tools=[exit_loop],
    output_key="outline_validation_result",
)

robust_blog_planner = LoopAgent(
    name="RobustBlogPlanner",
    description="Retries planning if validation fails",
    sub_agents=[blog_planner, outline_checker],
    max_iterations=2,
)

# --- SubAgent: Writer ---
blog_writer = Agent(
    name="BlogWriter",
    model=MODEL,
    description="Writes a technical blog",
    instruction="""
    Write a complete Markdown article from the outline in state 'blog_outline'.

    Guidelines:
    - Audience: software engineers; skip basics and focus on practical insight.
    - Explain both the 'how' and the 'why'.
    - Include concise code snippets where helpful.
    - Follow the outline's structure (H2/H3).
    - If state 'post_validation_result' contains "retry", revise the previous
      draft in state 'blog_post' to fix the listed issues instead of starting over.
    - Output only the final article in Markdown (no fence around the whole post).
    """,
    output_key="blog_post",
)

# --- Blog Post Validation Agent ---
post_checker = Agent(
    name="BlogPostValidationChecker",
    model=MODEL,
    description="Validates the final post and stops the loop once it passes",
    instruction="""
    Check state 'blog_post' for intro, clear sections matching the outline,
    conclusion, and technical clarity.
    If it passes:
      - Call the `exit_loop` tool.
      - Respond exactly "ok".
    Otherwise respond "retry" followed by the specific fixes needed.
    """,
    tools=[exit_loop],
    output_key="post_validation_result",
)

robust_blog_writer = LoopAgent(
    name="RobustBlogWriter",
    description="Retries writing if validation fails",
    sub_agents=[blog_writer, post_checker],
    max_iterations=2,
)

# --- Expose planner/writer as tools ---
planner_tool = AgentTool(agent=robust_blog_planner)
writer_tool = AgentTool(agent=robust_blog_writer)

# --- Root agent: Plans -> Writes ---
root_agent = Agent(
    name="BloggingAgent",
    model=MODEL,
    description="Minimal multi-agent blogger that plans and writes",
    instruction=f"""
    If the user gives a topic:
    1) Call the planner tool to generate the outline.
    2) Call the writer tool to produce the full draft.
    3) End with 3 alternate titles and 2 tweet-length hooks.

    Date: {datetime.datetime.now().strftime("%Y-%m-%d")}
    """,
    tools=[planner_tool, writer_tool],
)