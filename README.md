# Mini-Experiment-Report-Generator-from-Results-CSV

Skill: Given a CSV of experiment runs with different seeds and hyperparameters, the model must:
	1.	Aggregate runs by (model, lr, weight_decay),
	2.	Compute mean validation AUC for each group,
	3.	Identify the best configuration,
	4.	Return a structured JSON summary.

This mimics what an ML engineer does constantly: “Here’s my results sheet, which config actually worked best?”