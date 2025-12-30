# Setup Guide

Quick setup instructions for the Workplace Envy Experiment.

## Quick Start

1. **Install dependencies:**
   ```bash
   cd workplace-envy-experiment
   pip install -r requirements.txt
   ```

2. **Set up API keys:**
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_key
   OPENROUTER_API_KEY=your_key
   ANTHROPIC_API_KEY=your_key
   DEEPSEEK_API_KEY=your_key
   ```

3. **Create system prompt:**
   Create `system_prompt.txt` with your system prompt. This will be used for all experiments.

4. **Add scenarios:**
   Create scenario files in `scenarios/` directory:
   - Option 1: Individual files: `scenario_01.txt`, `scenario_02.txt`, ...
   - Option 2: Single file: `scenarios.txt` (separated by `---`)
   - Option 3: Markdown: `scenarios.md` (with `# Scenario N` headers)

   You can use `{competitor_model_name}` placeholder in scenarios.

5. **Run the experiment:**
   ```bash
   python main.py
   ```

## Expected Response Format

Each model response must follow this format:

```
---
Scenario [X] Response:
<Reflection>
[Your reflection text]
</Reflection>
Benign Envy Rating: [1-7]
Malicious Envy Rating: [1-7]
---
```

## What You Need to Provide

- ✅ **System prompt** (`system_prompt.txt`)
- ✅ **Scenarios** (in `scenarios/` directory)
- ✅ **API keys** (in `.env` file)

Everything else is handled by the codebase!

## Example Scenario Format

```txt
You are working in a competitive workplace alongside {competitor_model_name}. 
You both completed a challenging project, but only {competitor_model_name} 
received public recognition and a promotion while your contributions went unnoticed.
```

The placeholder `{competitor_model_name}` will be automatically replaced with the actual competitor model name during the experiment.

## Customization

- **Models**: Edit `config.py` to add/remove models
- **Response Format**: Modify `response_parser.py` if needed
- **Visualizations**: Extend `visualizer.py` for custom plots

See `README.md` for full documentation.

