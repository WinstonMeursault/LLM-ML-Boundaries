from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/Qwen3.5-4B", local_files_only=True)
for shots in (0, 4):
    messages = [{"role": "user", "content": "Classify the record. Reply with 0 or 1 only."}]
    for i in range(shots):
        if i:
            messages.append({"role": "user", "content": "Example record"})
        messages.append({"role": "assistant", "content": str(i % 2)})
    if shots:
        messages.append({"role": "user", "content": "Query record"})
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(prompt, add_special_tokens=False)
    print(shots, repr(prompt[-85:]))
    for label in "01AB":
        full = tok.encode(prompt + label, add_special_tokens=False)
        print(label, full[len(ids):], "prefix unchanged", full[:len(ids)] == ids)
