# Metrics for DMR prediction

## Ground truth data (simulations)
Computes the following metrics:

1.  DMC-level binary classification (are we correctly predicting whether individual CpGs are in a DMR). 
    
    > Output: 1 file with binary label for each CpG, and prediction of methylation-status

2.  Pseudo-recall, strict pseudo-precision, fragmented DMRs, over-extended DMRs:
    
    > Output 1: file of ground truth DMRs: binary label of whether 80% of DMR is covered by prediction(s). Heuristic estimate of recall.
    
    > Output 2: file of predicted DMRs: two primary binary labels (heuristic estimates of precision)

For precision-like metrics we define the following:

- A = Coverage **by** truth: >80% of prediction is covered by true DMR
- B = Coverage **of** truth: prediction covers >80% of a true DMR
    
    - Strict precision: $A \land B$ 
    - Fragmented DMRs: $A \land \neg B$ 
    - Over-extended DMRs: $\neg A \land B$ 

## Omnibenchmark

Requires as input:
- data (to get ground truth)
- predicted DMRs

### Debugging script:
```bash
python calculate_metrics.py --output "metrics=data/output/metrics.tar.gz" --data "./data/metilene_sim.tar.gz" --methods.called_DMRs "./data/cyberdmr_predicted_DMRs.bed"
```