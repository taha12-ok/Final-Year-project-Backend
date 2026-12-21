Total images evaluated: 6970

## frac_internal  (model: fracture, n=500)
- Input check rejected 4 (0.8%); warned 17
### all images (model alone): n=500
- Accuracy 98.8% (494/500, 95% CI 97.4–99.4)
- Sensitivity (fracture found) 98.3% (234/238, 95% CI 95.8–99.3)
- Specificity 99.2% (260/262, 95% CI 97.3–99.8)
- Balanced accuracy 98.8%
- AUC (P(Fractured)): 0.998
- Confusion matrix (rows = true ['Fractured', 'Not Fractured']): [[234, 4], [2, 260]]
- ECE T=1 (deployed): 0.063; mean confidence 92.5% vs accuracy 98.8%
- ECE learned T=0.4713: 0.009; mean confidence 98.3% vs accuracy 98.8%
### images that pass the input check: n=496
- Accuracy 98.8% (490/496, 95% CI 97.4–99.4)
- Sensitivity (fracture found) 98.3% (234/238, 95% CI 95.8–99.3)
- Specificity 99.2% (256/258, 95% CI 97.2–99.8)
- Balanced accuracy 98.8%
- AUC (P(Fractured)): 0.998
- Confusion matrix (rows = true ['Fractured', 'Not Fractured']): [[234, 4], [2, 256]]
- ECE T=1 (deployed): 0.063; mean confidence 92.4% vs accuracy 98.8%
- ECE learned T=0.4713: 0.009; mean confidence 98.3% vs accuracy 98.8%

## frac_external_FracAtlas  (model: fracture, n=4024)
- Input check rejected 225 (5.6%); warned 177
### all images (model alone): n=4024
- Accuracy 64.8% (2607/4024, 95% CI 63.3–66.2)
- Sensitivity (fracture found) 59.7% (428/717, 95% CI 56.1–63.2)
- Specificity 65.9% (2179/3307, 95% CI 64.3–67.5)
- Balanced accuracy 62.8%
- AUC (P(Fractured)): 0.673
- Confusion matrix (rows = true ['Fractured', 'Not Fractured']): [[428, 289], [1128, 2179]]
- ECE T=1 (deployed): 0.136; mean confidence 78.4% vs accuracy 64.8%
- ECE learned T=0.4713: 0.237; mean confidence 88.5% vs accuracy 64.8%
### images that pass the input check: n=3799
- Accuracy 66.8% (2538/3799, 95% CI 65.3–68.3)
- Sensitivity (fracture found) 58.8% (408/694, 95% CI 55.1–62.4)
- Specificity 68.6% (2130/3105, 95% CI 66.9–70.2)
- Balanced accuracy 63.7%
- AUC (P(Fractured)): 0.682
- Confusion matrix (rows = true ['Fractured', 'Not Fractured']): [[408, 286], [975, 2130]]
- ECE T=1 (deployed): 0.112; mean confidence 78.0% vs accuracy 66.8%
- ECE learned T=0.4713: 0.215; mean confidence 88.3% vs accuracy 66.8%

## brain_sartaj_testing  (model: brain, n=394)
- Input check rejected 2 (0.5%); warned 4
### all images (model alone): n=394
- Accuracy 81.7% (322/394, 95% CI 77.6–85.2)
- Glioma: sensitivity 39.0% (39/100, 95% CI 30.0–48.8), specificity 99.7%, AUC 0.851
- Meningioma: sensitivity 100.0% (115/115, 95% CI 96.8–100.0), specificity 82.4%, AUC 0.953
- No Tumor: sensitivity 99.0% (104/105, 95% CI 94.8–99.8), specificity 92.4%, AUC 0.989
- Pituitary: sensitivity 86.5% (64/74, 95% CI 76.9–92.5), specificity 100.0%, AUC 0.993
- Confusion matrix (rows = true ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary'], cols = predicted): [[39, 39, 22, 0], [0, 115, 0, 0], [1, 0, 104, 0], [0, 10, 0, 64]]
- ECE T=1 (deployed): 0.113; mean confidence 92.8% vs accuracy 81.7%
- ECE learned T=0.5943: 0.158; mean confidence 97.5% vs accuracy 81.7%
### images that pass the input check: n=392
- Accuracy 81.9% (321/392, 95% CI 77.8–85.4)
- Glioma: sensitivity 39.4% (39/99, 95% CI 30.3–49.2), specificity 99.7%, AUC 0.849
- Meningioma: sensitivity 100.0% (115/115, 95% CI 96.8–100.0), specificity 82.3%, AUC 0.952
- No Tumor: sensitivity 99.0% (103/104, 95% CI 94.8–99.8), specificity 92.7%, AUC 0.989
- Pituitary: sensitivity 86.5% (64/74, 95% CI 76.9–92.5), specificity 100.0%, AUC 0.993
- Confusion matrix (rows = true ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary'], cols = predicted): [[39, 39, 21, 0], [0, 115, 0, 0], [1, 0, 103, 0], [0, 10, 0, 64]]
- ECE T=1 (deployed): 0.114; mean confidence 93.0% vs accuracy 81.9%
- ECE learned T=0.5943: 0.160; mean confidence 97.7% vs accuracy 81.9%

## brain_external_navoneel  (model: brain, n=253)
- Input check rejected 9 (3.6%); warned 2
### all images (model alone): n=253
- Binary tumour vs no tumour: accuracy 77.5% (196/253, 95% CI 71.9–82.2)
- Sensitivity (tumour found) 63.2% (98/155, 95% CI 55.4–70.4); specificity 100.0% (98/98, 95% CI 96.2–100.0)
- AUC (tumour score = 1 − P(No Tumor)): 0.930
- ECE T=1 (deployed): 0.043; mean confidence 95.7% vs accuracy 100.0%
- ECE learned T=0.5943: 0.006; mean confidence 99.4% vs accuracy 100.0%
### images that pass the input check: n=244
- Binary tumour vs no tumour: accuracy 78.3% (191/244, 95% CI 72.7–83.0)
- Sensitivity (tumour found) 63.9% (94/147, 95% CI 55.9–71.3); specificity 100.0% (97/97, 95% CI 96.2–100.0)
- AUC (tumour score = 1 − P(No Tumor)): 0.930
- ECE T=1 (deployed): 0.039; mean confidence 96.1% vs accuracy 100.0%
- ECE learned T=0.5943: 0.002; mean confidence 99.8% vs accuracy 100.0%

## kidney_external_yildirim  (model: kidney, n=1799)
- Input check rejected 0 (0.0%); warned 2
### all images (model alone): n=1799
- True Stone (n=790): predicted {'Stone': 749, 'Cyst': 16, 'Tumor': 25}
- True Normal (n=1009): predicted {'Stone': 886, 'Cyst': 114, 'Tumor': 9}
- Stone sensitivity (predicted Stone) 94.8% (749/790, 95% CI 93.0–96.2)
- Normal specificity (predicted Normal) 0.0% (0/1009, 95% CI 0.0–0.4)
- Stone-vs-normal accuracy (only Stone/Normal counted as right) 41.6% (749/1799, 95% CI 39.4–43.9)
- AUC (P(Stone)): 0.713
- ECE T=1 (deployed): 0.487; mean confidence 90.3% vs accuracy 41.6%
- ECE learned T=0.2893: 0.558; mean confidence 97.4% vs accuracy 41.6%
### images that pass the input check: n=1799
- True Stone (n=790): predicted {'Stone': 749, 'Cyst': 16, 'Tumor': 25}
- True Normal (n=1009): predicted {'Stone': 886, 'Cyst': 114, 'Tumor': 9}
- Stone sensitivity (predicted Stone) 94.8% (749/790, 95% CI 93.0–96.2)
- Normal specificity (predicted Normal) 0.0% (0/1009, 95% CI 0.0–0.4)
- Stone-vs-normal accuracy (only Stone/Normal counted as right) 41.6% (749/1799, 95% CI 39.4–43.9)
- AUC (P(Stone)): 0.713
- ECE T=1 (deployed): 0.487; mean confidence 90.3% vs accuracy 41.6%
- ECE learned T=0.2893: 0.558; mean confidence 97.4% vs accuracy 41.6%
