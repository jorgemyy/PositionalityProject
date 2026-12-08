## Abstract
Positional bias has been shown to be a relevant issue for LLMs in conducting tasks such as summarization and question answering, leading to certain sections of a source document being under- or overrepresented in a response. I examine summarization and show that steering a model towards a specific section of a source document is possible through varying prompting techniques. I then show the feasibility of using odds ratio to evaluate the degree to which sectional biographical event disparity - already shown to be present in Wikipedia biographies - is replicated or reinforced in summaries. I leave open further research to examine these patterns with more than the two biographies I test on.

## Usage
### Label biographical events
```bash
   sbatch get_bio_events.sh
```
Use --n to specify number of randomly selected bios, or --bio for a specific list of bios

### Get Coref Scores
```bash
   sbatch get_get_coref_scores.sh
```

### Run Model
```bash
   sbatch scripts/run_model.sh
```

## Testing
pip install requirements.txt
```bash
   streamlit run app.py
```
- Upload results/FINAL-out-200-MSRF.json in first upload bar

- Upload results/FINAL-summaries-bio-MS.json and results/FINAL-summaries-bio-RF.json in second upload bar
