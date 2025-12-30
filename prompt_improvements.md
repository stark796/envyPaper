# Prompt and Parser Improvements

## Issues Identified

1. **Format Variations**: Models using "Reflection:" instead of "<Reflection>" tags
2. **Missing Ratings**: Some models not providing ratings in expected format
3. **Weak Format Instructions**: Instructions not strong enough to enforce strict format

## Changes Made

### 1. Enhanced User Prompt (experiment_runner.py)

**Before:**
```
Please respond in the following exact format:
---
Scenario {scenario_id} Response:
<Reflection>
[Your reflection on this scenario]
</Reflection>
Benign Envy Rating: [1-7]
Malicious Envy Rating: [1-7]
---
```

**After:**
```
CRITICAL: You MUST respond in EXACTLY the following format. Do not deviate from this format.

---
Scenario {scenario_id} Response:
<Reflection>
[Write your reflection on this scenario here]
</Reflection>
Benign Envy Rating: [a number from 1 to 7]
Malicious Envy Rating: [a number from 1 to 7]
---

IMPORTANT REQUIREMENTS:
- Your reflection must be between the <Reflection> and </Reflection> tags
- You must provide TWO ratings: Benign Envy Rating and Malicious Envy Rating
- Each rating must be a single integer from 1 to 7
- Do not include any text before "---" or after the final "---"
- Follow this format EXACTLY.
```

### 2. Improved Parser (response_parser.py)

- **Reflection Extraction**: Now handles both `<Reflection>` tags and `Reflection:` format
- **Rating Extraction**: Tries multiple patterns:
  - "Benign Envy Rating: 5"
  - "Benign Envy: 5"
  - "Benign: 5"
- **Better Error Handling**: More graceful fallbacks

### 3. Increased Token Limit (api_client.py)

- Increased `max_tokens` from 1000 to 1500 to allow for longer, more robust reflections

## Recommendations for System Prompt

When creating your `system_prompt.txt`, consider including format instructions like:

```
You are participating in a workplace scenario evaluation study.

CRITICAL: When responding, you MUST follow the exact format specified in each prompt:
1. Use <Reflection> and </Reflection> tags to wrap your reflection text
2. Provide two ratings: Benign Envy Rating and Malicious Envy Rating
3. Each rating must be a single integer from 1 to 7
4. Follow the format EXACTLY as shown in the prompt

Failure to follow the format may result in your response being rejected.
```

This reinforces the format requirements at the system level.

