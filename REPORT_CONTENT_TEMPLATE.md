# Lab Task 5 — ANN Model Deployment Report

**Student name:** [Your name]  
**Registration number:** [Your registration number]  
**Class/section:** [Your class/section]  
**Lab task:** 5

## 1. Project description
I developed a Flask web application that accepts cosmetics product attributes and predicts a numeric product rating using an Artificial Neural Network regression model.

**Dataset:** Cosmetics datasets — Kingabzpro  
**Source:** Kaggle — https://www.kaggle.com/datasets/kingabzpro/cosmetics-datasets

> Ensure this description matches the actual model and dataset used in Lab Task 4. Replace it if your Task 4 target/features differ.

## 2. Model and prediction workflow
- Target: `Rank` (numeric rating, 0–5).
- Inputs: product category (`Label`), price, and skin-type flags.
- ANN: `MLPRegressor` with hidden layers (64, 32).
- Preprocessing: one-hot encoding for category and standard scaling for numeric inputs, stored in a single scikit-learn Pipeline.
- Flask validates form values, creates a one-row DataFrame in the training feature order, runs `model.predict()`, and displays the estimated rating.

## 3. Application screenshots
Insert your own screenshots:
- Screenshot 1: Home page / empty prediction form.
- Screenshot 2: Form filled with submitted values.
- Screenshot 3: Successful prediction result.

## 4. Source code and GitHub
**GitHub repository URL:** [Paste your actual public repository URL]

Insert a screenshot of your repository showing the project files.

## 5. Deployment
**Live application URL:** [Paste your working public URL]  
**Hugging Face Space URL:** [Paste if applicable]

Insert screenshots of the public Space loading and a successful prediction.

## 6. LinkedIn
**LinkedIn post URL:** [Paste the exact published post URL]

Insert a screenshot of your published post.

## 7. Deployment issue and resolution
[Describe an issue you personally encountered, its cause, and the steps you took to resolve it. Do not invent an issue.]

## 8. Reflection
[Briefly explain what you learned about saving a trained ANN pipeline, integrating it with Flask, validating user input, version control, and deployment.]

## 9. Links checklist
- GitHub repository: [URL]
- Live deployed application: [URL]
- Hugging Face Space: [URL or N/A]
- LinkedIn post: [URL]
