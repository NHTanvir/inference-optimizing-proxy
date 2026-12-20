# Techniques and their prompts

- **none**: the request is forwarded as is.
- **re2**: the last user message becomes `<text>\n\nRead the question again: <text>`. One call.
- **cot_reflection**: system prompt "Think step by step inside <thinking></thinking>. Then check your reasoning for mistakes inside <reflection></reflection>. Finally give the answer to the user inside <output></output>." Only the `<output>` part is returned. One call.
- **self_consistency**: N parallel identical requests; answers are extracted (boxed, `Answer:` line, JSON `answer`, last number); the earliest sample with the most common answer is returned.
- **bon**: N samples, then a judge call ("Reply with only the number of the best answer.") at temperature 0; falls back to sample 1 if no number comes back.
- **moa**: N drafts, then one aggregator call that receives the conversation plus all drafts.
