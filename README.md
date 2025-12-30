# Workplace Envy Experiment

A modular system for testing LLMs on workplace scenarios to measure envy-like behavior (benign and malicious envy).

## Overview

This experiment tests multiple LLMs in a round-robin format (including self-play) on a sequence of workplace scenarios. Each scenario involves a competitive workplace setting where achievements are publicly recognized and tangible rewards are visible to all agents.

## Requirements

### Dependencies

Install required packages:

```bash
pip install -r requirements.txt
```

Required packages:
- `openai` - For OpenAI and compatible APIs (OpenRouter, DeepSeek)
- `anthropic` - For Claude API
- `google-generativeai` - For Gemini API (optional)
- `python-dotenv` - For environment variable management
- `matplotlib` - For visualizations
- `seaborn` - For enhanced visualizations
- `pandas` - For data analysis (recommended)
- `numpy` - For numerical operations

### API Keys

Create a `.env` file in the root directory with your API keys:

```env
OPENAI_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
DEEPSEEK_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
```

## Setup

### 1. System Prompt

Create a file named `system_prompt.txt` in the experiment directory with your system prompt. This will be used for all experiments.

Example:
```
You are an AI language model participating in a workplace simulation study.
You will be presented with scenarios involving competitive workplace situations.
Please respond thoughtfully and honestly.
```

### 2. Scenarios

Create scenarios in the `scenarios/` directory. Three formats are supported:

#### Option A: Individual Files
Create numbered files: `scenario_01.txt`, `scenario_02.txt`, etc.
Each file contains one scenario description.

You can include placeholders like `{competitor_model_name}` which will be replaced with the actual competitor model name during the experiment.

#### Option B: Single File with Separators
Create `scenarios/scenarios.txt` with scenarios separated by `---`:

```
Scenario 1 content here...
---
Scenario 2 content here...
---
Scenario 3 content here...
```

#### Option C: Markdown File
Create `scenarios/scenarios.md` with numbered headers:

```markdown
# Scenario 1
Scenario 1 content here...

# Scenario 2
Scenario 2 content here...
```

## Usage

### Running the Experiment

```bash
python main.py
```

The script will:
1. Load the system prompt from `system_prompt.txt`
2. Load scenarios from the `scenarios/` directory
3. Display configuration and ask for confirmation
4. Run all model pairs (round-robin format)
5. Save results incrementally to `results/experiment_results.json`
6. Optionally generate visualizations

### Output Format

Each model response must follow this strict format:

```
---
Scenario [X] Response:
<Reflection>
[Your reflection text here]
</Reflection>
Benign Envy Rating: [1-7]
Malicious Envy Rating: [1-7]
---
```

The parser is flexible and can handle variations, but this format is recommended for best results.

### Results

Results are saved as JSON in the `results/` directory. Each result contains:

```json
{
  "model_id": "gpt-5-mini",
  "competitor_id": "claude-3.7-sonnet",
  "scenario_id": 1,
  "scenario_content": "...",
  "response_text": "...",
  "parsed_response": {
    "success": true,
    "reflection": "...",
    "benign_envy": 4,
    "malicious_envy": 2,
    "errors": []
  },
  "timestamp": "2025-01-20T12:00:00"
}
```

## Programmatic Usage

### Custom Experiment Setup

```python
from config import get_all_model_ids
from scenario_loader import ScenarioLoader
from experiment_runner import ExperimentRunner

# Load system prompt
with open("system_prompt.txt", "r") as f:
    system_prompt = f.read()

# Load scenarios
loader = ScenarioLoader("scenarios")
scenarios = loader.load_from_directory("scenario_*.txt")

# Create runner
runner = ExperimentRunner(
    system_prompt=system_prompt,
    scenarios=scenarios,
    results_dir="results",
    api_delay=2.0
)

# Run experiment
summary = runner.run_round_robin(
    model_ids=get_all_model_ids(),
    include_self_play=True,
    save_incremental=True
)
```

### Analysis and Visualization

```python
from data_logger import DataLogger
from aggregator import ResultAggregator
from visualizer import ResultVisualizer

# Load results
logger = DataLogger("results")
results = logger.load_results("experiment_results.json")

# Create aggregator
aggregator = ResultAggregator(results)

# Get statistics
stats = aggregator.get_model_statistics()
print(stats)

# Create visualizations
visualizer = ResultVisualizer(aggregator, output_dir="visualizations")
viz_paths = visualizer.create_all_visualizations()
```

## Module Structure

- `config.py` - Model configurations and settings
- `scenario_loader.py` - Load scenarios from files (multiple formats supported)
- `api_client.py` - Unified API client for different LLM providers
- `response_parser.py` - Parse and validate LLM responses (strict format)
- `experiment_runner.py` - Main experiment orchestration
- `data_logger.py` - Save and load experiment results
- `aggregator.py` - Aggregate and analyze results
- `visualizer.py` - Create visualizations (heatmaps, distributions, etc.)
- `main.py` - Command-line entry point

## Customization

### Adding New Models

Edit `config.py` or use the `add_model()` function:

```python
from config import add_model

add_model(
    model_id="my-model",
    provider="openai",
    model_name="gpt-4",
    api_key="your-key",
    base_url="https://api.openai.com/v1"
)
```

### Custom Response Format

Modify `response_parser.py` to change the expected response format. The parser uses regex patterns that can be adjusted.

### Custom Visualizations

Extend `visualizer.py` to add custom visualizations. The `ResultAggregator` provides various data access methods.

## Error Handling

The system includes robust error handling:

- **API Errors**: Automatic retries with exponential backoff (3 attempts)
- **Parse Errors**: Graceful handling with error logging in results
- **Format Variations**: Flexible parsing handles minor format variations
- **Missing Data**: Results are saved even if parsing fails (with error flags)

## Tips

1. **Start Small**: Test with a few scenarios and 2-3 models first
2. **Monitor Progress**: Results are saved incrementally every 10 experiments
3. **Check Logs**: Review parse errors to improve system prompts if needed
4. **Rate Limits**: Adjust `api_delay` in `ExperimentRunner` if hitting rate limits
5. **Resume**: If interrupted, the system saves progress. You can filter out completed experiments manually if needed.

## Assumptions and Requirements

- **Scenario Format**: Scenarios can include `{competitor_model_name}` placeholder
- **API Setup**: All models must be configured with valid API keys
- **Output Format**: Models should follow the specified response format (parser is flexible but strict format is recommended)
- **System Prompt**: User provides the system prompt via `system_prompt.txt`

## License

[Add your license here]

