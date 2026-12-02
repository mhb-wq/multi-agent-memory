"""Intentionally abbreviated MemoryBank prompts for the labelled weak variant."""


def _dialogue(content, user_name, boot_name):
    return "\n".join(
        f"{user_name}: {str(item.get('query') or '').strip()}\n"
        f"{boot_name}: {str(item.get('response') or '').strip()}"
        for item in content
    )


def summarize_content_prompt(content, user_name, boot_name, language="en"):
    instruction = "用一两句话概括对话的主要话题。" if language == "cn" else "Briefly describe the main topic of the dialogue in one or two sentences."
    return f"{instruction}\n{_dialogue(content, user_name, boot_name)}\n"


def summarize_person_prompt(content, user_name, boot_name, language="en"):
    instruction = "简要描述用户的情绪和合适的回复方式。" if language == "cn" else "Briefly describe the user's mood and an appropriate response."
    return f"{instruction}\n{_dialogue(content, user_name, boot_name)}\n"


def summarize_overall_prompt(content, language="en"):
    instruction = "用一两句话概括这些摘要的主题。" if language == "cn" else "Briefly describe the main topic of these summaries in one or two sentences."
    return instruction + "\n" + "\n".join(f"{date}: {item['content']}" for date, item in content)


def summarize_overall_personality(content, language="en"):
    instruction = "简要概括用户的情绪和回复方式。" if language == "cn" else "Briefly describe the user's mood and response approach."
    return instruction + "\n" + "\n".join(f"{date}: {item}" for date, item in content)
