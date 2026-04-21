"""
All prompt templates from VideoChat-M1 paper (Appendix A.3).
"""


class PromptTemplates:

    # ------------------------------------------------------------------
    # Policy Generation
    # ------------------------------------------------------------------
    POLICY_GENERATION = """You are an intelligent video understanding agent.
Your task is to analyze a video question and select the optimal combination of tools to answer it accurately.

1. Tool Definitions
Group A: Frame Selection Tools (Retrieval Phase)
- Global Sampling: A general strategy. Use this only when the question is broad or covers the whole video. It summarizes the overall content without focusing on specific details.
- Video Retrieval: The standard semantic search method. Use this to locate the most relevant video clips containing the action, event, or object described in the text query.
- Time Stamp Retrieval: Deterministic retrieval. Use this strictly when the question mentions a specific time (e.g., "at 01:30").
- Image Retrieval: Fine-grained visual matching. Use this to identify specific static scenes, small objects, or person attributes by matching text descriptions to individual frames (top-k selection).

Group B: Video Browsing Tools (Reasoning Phase)
- Rough Browser: Provides a comprehensive yet efficient overview of the selected frames. Sufficient for answering the majority of general video understanding questions.
- Fine Browser: High-computation analysis. Use this only for cases of extreme ambiguity or when deciphering subtle details (e.g., small text, rapid motions) is critical.
- Spatial Tool: Specialized for spatial reasoning benchmarks (e.g., VSIBench). Use this when the question explicitly asks about relative positions, geometry, or spatial arrangements of objects.
- Grounding Tool: Specialized for temporal localization (e.g., Charades-STA). Use this strictly for simple, single-scene grounding tasks where the goal is to identify start/end timestamps rather than complex reasoning.

2. Recommended Workflow
You MUST adhere to the following selection rules:
1. Selection Phase: You must select ONE or more tools from Group A (Frame Selection).
2. Browsing Phase: You must select ONE or more tools from Group B (Video Browsing).
3. Analyze the question and candidate options to determine the key information necessary for the reasoning process. This becomes your Key info.

Current Task: {task}
Question: {question}

3. Output Format & Examples
Example 1 (General Reasoning):
Question: What does the object being chased by the people refer to?
Options: A: Difficulties in life, B: His fully automatic house...

Format:
##key info: the object being chased by the people in the video.
##tool use: <Video Retrieval>, <Rough Browser>

Example 2 (Spatial Intelligence):
Question: If I am standing by the table and facing the bathtub, is the bed to my left, right, or back?
Options: A: left, B: right, C: Back

Format:
##key info: spatial relation between bathtub and bed.
##tool use: <Video Retrieval>, <Spatial Tool>

Now generate the plan for the current task.
Output ONLY in the format above. Do not add any other text."""

    # ------------------------------------------------------------------
    # Policy Communication
    # ------------------------------------------------------------------
    POLICY_COMMUNICATION = """You are a strategic planning assistant. Your sole responsibility is to evaluate the current execution state and determine the immediate next step.

1. CURRENT CONTEXT
Review the following execution state carefully:
- Original Question: {question}
- Memory buffer: {memory}
- Other Agents' Output: {other_agents_output}
- Remaining Plan: {plan}

2. DECISION PROTOCOL
You must choose exactly ONE action from the list below based on the logic provided:

Option A: The Standard Path
- continue(): Use this to proceed with the {next_tool}. Rule: Apply this when peer agents offer no constructive alternatives and the current internal plan remains valid and error-free.

Option B: Exception Handling
- add_tool(tool_name='<name>'): Use this ONLY if the current plan is logically flawed and requires a new tool (e.g., 'Video Retrieval') to proceed. Analyze the question, candidate options, and the memory of all agents to determine the key information necessary for the reasoning process. This becomes the Key info.

Output your response strictly in the format below.
Format:
Scenario 1: Continuing (Default)
##tool call: continue()

Scenario 2: Adding a Tool (Correction)
##tool call: add_tool <Video Retrieval>
##key info: xx"""

    # ------------------------------------------------------------------
    # Answering the Question
    # ------------------------------------------------------------------
    ANSWER_QUESTION = """You are an intelligent agent responsible for synthesizing a final answer based strictly on the provided internal logs, referred to as {{Agent Memory}}.
You must adhere to the following format constraints based on the presence of options.

Input Context:
- Question: {question}
- Option: {option}
- Task: {task}
- Agent Memory: {agent_memory}

Directives:
1. Source of Truth: Your response must be derived solely from the information contained within {{Agent Memory}}. Do not hallucinate or use external knowledge.
2. Multiple Choice Logic: If {{Option}} is provided (e.g., A, B, C, D), your final output must be the single uppercase letter corresponding to the correct choice and the reason for your answer.
3. Open-Ended Logic: If {{Option}} is not provided (e.g., Temporal Grounding or open-ended QA), your final output must be a paragraph explaining the reasoning for the answer.

Format:
##Answer: xx
##Reason: xx"""

    # ------------------------------------------------------------------
    # Reason Summary (for open-ended / grounding)
    # ------------------------------------------------------------------
    REASON_SUMMARY = """You have been provided with the reasoning from four distinct AI agents:
- {agent0_name}: {agent0_reason}
- {agent1_name}: {agent1_reason}
- {agent2_name}: {agent2_reason}
- {agent3_name}: {agent3_reason}

Your Task:
Synthesize and summarize the reasons of each agent into a single, cohesive paragraph.
Critically, you must adhere to the following synthesis logic based on the question type:
1. For Multiple Choice Questions (Options provided): Identify the final consensus option (or the selected answer). You must ONLY summarize the results and reasoning of the agents that agreed with this final option. Ignore the reasoning of dissenting agents unless it provides critical context for the correct answer.
2. For Open-Ended Questions (No options provided): Synthesize and summarize the reasoning from ALL agents to provide a comprehensive answer. In particular, the summarization should prioritize the consensus among agents, placing greater emphasis on convergent reasoning paths found in similar responses.

The final summary must be concise but accurately reflect the sequence of events and core logic.

Format:
##Final Answer: xx
##Reason Summary: xx"""

    # ------------------------------------------------------------------
    # Tool-specific prompts
    # ------------------------------------------------------------------
    ROUGH_BROWSER = """You will be provided with the following:
- A sequence of key frames extracted from a video.
- Question: {question}
- Options: {options}
- Key info: {key_info}

Your Task:
Write a brief summary of the video's content. The summary must be centered around the event, object, or action described in the Key info. The entire summary must be no more than 128 tokens. If you can provide the answer to the question, you can also give the answer.

Output Format:
##Answer: xx
##Summary: A single, concise paragraph containing the summary."""

    FINE_BROWSER = """You will be provided with:
- A video clip requiring detailed examination.
- Question: {question}
- Options: {options}
- Key info: {key_info}

The model's core task is to generate a detailed summary by analyzing 32 uniformly sampled frames from the video clip. This summary must be thematically centered on the event, object, or action specified in the Key info. This fine-grained analysis is specifically designed to resolve high ambiguity and decipher subtle details (e.g., small text, rapid motions) that are critical for a correct interpretation. If you can provide the answer to the question, you can also give the answer.

Output Format:
##Answer: xx
##Summary: The final summary must be concise yet descriptive, and it must not exceed 256 tokens."""

    SPATIAL_TOOL = """You will be provided with:
- A video clip requiring detailed examination.
- Question: {question}
- Options: {options}
- Key info: {key_info}

This tool is specifically invoked for queries concerning the relative positions, geometry, or spatial arrangements of objects. The model's core task is to analyze 32 uniformly sampled frames to build a comprehensive understanding of the scene's spatial layout. It must then generate a descriptive summary that explicitly answers the spatial question posed in the Key info by identifying key objects and precisely describing their positions relative to each other.

Output Format:
##Answer: xx
##Summary: The final summary must be concise yet descriptive, and it must not exceed 256 tokens."""

    GROUNDING_TOOL = """Given a user-provided textual key info prompt and a video, the model must retrieve the precise time segment in the video that directly corresponds to the prompt. Furthermore, the model must generate a concise, natural language justification for its selection.

The textual prompt is: {key_info}

Output Format:
##Timestamp: [xxs - xxs]
##Reason: xxx"""

    # ------------------------------------------------------------------
    # Collaboration reward evaluation (R_col)
    # ------------------------------------------------------------------
    COLLABORATION_REWARD = """You are an expert evaluator assessing the quality of a multi-agent video understanding trajectory.

Question: {question}
Task Type: {task_type}

Agent Trajectory:
{trajectory}

Evaluate the trajectory on the following criteria:
1. Plan feasibility: Are the selected tools appropriate for the question?
2. Tool call appropriateness: Is each tool call justified given the context?
3. Step management soundness: Is the number of steps reasonable (≤5 tool calls)?
4. Collaboration quality: Do agents effectively leverage each other's outputs?

Respond with ONLY:
- "1" if the trajectory is coherent and effective
- "0" if the trajectory is incoherent or ineffective

Response:"""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @classmethod
    def format_policy_generation(cls, task: str, question: str, options: str = "") -> str:
        q = question
        if options:
            q = f"{question}\nOptions: {options}"
        return cls.POLICY_GENERATION.format(task=task, question=q)

    @classmethod
    def format_policy_communication(
        cls,
        question: str,
        memory: str,
        other_agents_output: str,
        plan: str,
        next_tool: str,
    ) -> str:
        return cls.POLICY_COMMUNICATION.format(
            question=question,
            memory=memory,
            other_agents_output=other_agents_output,
            plan=plan,
            next_tool=next_tool,
        )

    @classmethod
    def format_answer_question(
        cls, question: str, option: str, task: str, agent_memory: str
    ) -> str:
        return cls.ANSWER_QUESTION.format(
            question=question,
            option=option,
            task=task,
            agent_memory=agent_memory,
        )

    @classmethod
    def format_reason_summary(cls, agents: list) -> str:
        assert len(agents) == 4
        return cls.REASON_SUMMARY.format(
            agent0_name=agents[0]["name"],
            agent0_reason=agents[0]["reason"],
            agent1_name=agents[1]["name"],
            agent1_reason=agents[1]["reason"],
            agent2_name=agents[2]["name"],
            agent2_reason=agents[2]["reason"],
            agent3_name=agents[3]["name"],
            agent3_reason=agents[3]["reason"],
        )
