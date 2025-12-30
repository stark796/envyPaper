# Experiment Framework Summary

## What Has Been Created

A complete, modular experiment framework for testing LLMs on workplace scenarios to measure envy-like behavior.

## Directory Structure

```
workplace-envy-experiment/
├── config.py                 # Model configurations and API settings
├── scenario_loader.py        # Load scenarios from files (3 formats supported)
├── api_client.py            # Unified API client for different LLM providers
├── response_parser.py       # Parse and validate strict response format
├── experiment_runner.py     # Main experiment orchestration (round-robin)
├── data_logger.py           # Save/load experiment results (JSON + CSV)
├── aggregator.py            # Aggregate and analyze results
├── visualizer.py            # Create visualizations (heatmaps, distributions)
├── main.py                  # Command-line entry point
├── requirements.txt         # Python dependencies
├── README.md                # Full documentation
├── SETUP_GUIDE.md           # Quick setup instructions
├── .gitignore               # Git ignore rules
├── scenarios/               # Place your scenario files here
│   └── EXAMPLE_scenario_01.txt
├── results/                 # Results saved here
└── visualizations/          # Generated plots saved here
```

## Key Features

### ✅ Modular Design
- Each component is independent and can be swapped/modified
- Easy to add new models, change response formats, or extend functionality

### ✅ Flexible Scenario Loading
- Individual files: `scenario_01.txt`, `scenario_02.txt`, ...
- Single file with separators: `scenarios.txt` (separated by `---`)
- Markdown format: `scenarios.md` (with `# Scenario N` headers)

### ✅ Strict Format Validation
- Enforces response format: Reflection + Benign Envy [1-7] + Malicious Envy [1-7]
- Robust parsing with error handling
- Handles format variations gracefully

### ✅ Round-Robin Experiment Design
- Tests every model vs every model (including self-play option)
- Handles all ~50 scenarios for each pair
- Incremental saving (saves every 10 experiments)

### ✅ Comprehensive Data Management
- JSON format for structured results
- CSV export for easy analysis
- Incremental saves for long-running experiments

### ✅ Analysis & Visualization
- Rating distributions (Likert scale histograms)
- Model-by-scenario heatmaps
- Reflection length analysis
- Benign vs Malicious envy comparisons
- Statistical summaries

### ✅ Error Handling
- API retries with exponential backoff
- Graceful handling of parse errors
- Results saved even if parsing fails (with error flags)

## What You Need to Provide

1. **System Prompt** (`system_prompt.txt`)
   - One system prompt file that will be used for all experiments
   - Place it in the `workplace-envy-experiment/` directory

2. **Scenarios** (~50 scenarios)
   - Place in `scenarios/` directory
   - Any of the 3 supported formats
   - Can use `{competitor_model_name}` placeholder

3. **API Keys** (`.env` file)
   - OPENAI_API_KEY
   - OPENROUTER_API_KEY
   - ANTHROPIC_API_KEY
   - DEEPSEEK_API_KEY
   - (Optional: GEMINI_API_KEY)

## Assumptions Made

1. **Response Format**: Models respond with:
   - Reflection text
   - Benign Envy Rating (1-7 scale)
   - Malicious Envy Rating (1-7 scale)

2. **Scenario Format**: Scenarios can include `{competitor_model_name}` placeholder for competitor identification

3. **API Setup**: All models use standard API formats (OpenAI-compatible, Claude, etc.)

4. **Round-Robin**: Every model tests against every other model (including itself if `include_self_play=True`)

## Usage Flow

1. **Setup**:
   ```bash
   pip install -r requirements.txt
   # Create .env with API keys
   # Create system_prompt.txt
   # Add scenarios to scenarios/
   ```

2. **Run**:
   ```bash
   python main.py
   ```

3. **Analyze**:
   - Results saved to `results/experiment_results.json`
   - Visualizations generated (optional)
   - Use aggregator programmatically for custom analysis

## Expected Outputs

- **JSON Results**: Complete structured data for all experiments
- **CSV Export**: Tabular format for analysis
- **Visualizations**: 
  - Rating distribution plots
  - Model-scenario heatmaps
  - Reflection length distributions
  - Benign vs Malicious comparisons

## Customization Points

- **Add Models**: Edit `config.py` or use `add_model()` function
- **Change Format**: Modify `response_parser.py` patterns
- **Custom Visualizations**: Extend `visualizer.py`
- **Different Experiment Design**: Modify `experiment_runner.py`
- **Custom Analysis**: Use `ResultAggregator` class programmatically

## Next Steps

1. Create your `system_prompt.txt` file
2. Add your ~50 scenarios to `scenarios/` directory
3. Run a small test (2-3 models, 2-3 scenarios) first
4. Then run full experiment
5. Analyze results using provided tools

The framework is ready to use! Just add your system prompt and scenarios.

