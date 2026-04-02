In this week, you are expected to develop more methods to improve task performance. You also need to make a few submission to the Kaggle leaderboard. The purpose of this week is to iterate the whole shared task pipeline: **model development -> making predictions -> result submission -> model development**. You will repeat this workflow multiple times in the coming weeks. So it is extremely important to set up a good pipeline at the beginning. Your first model is supposed to be bad, and you are not expected to provide good results. But in this week, you are expected to push the performance to the limit as much as you can. 

You need to create a folder called `milestone5` in your Group Repo. Your progress report should be written in the Overleaf project with the ACL template. Please also include a PDF version of the report in the project folder. 


## Result Submission
rubric={accuracy:9}  

Please make **n-1** (n=number of team members) submissions to the official leaderboard. These submissions should be from different methods you develop.

## Model development
rubric={accuracy:30}  

You are required to build **n-1** (n=number of team members) new methods this week. You must include the following items in your description of each model/method. In fact, you should keep this level of documentation for all your models. If there is an official baseline available, you can use that as your baseline. But you still need to run the official script to train and evaluate the model, in order to complete the following steps.

### Model description
You need to describe the details of your model in the progress report **in the Overleaf document**. Please justify how these methods are different from each other and from what you implemented last week. 

### Implementation
Please put your implementation scripts in the `milestone5` folder. You should include the official evaluation code in your implementation. Please try to write your scripts as Python scripts `script.py` rather than Jupyter Notebooks `script.ipynb`. Notebooks are not optimized for developing complex projects and they encourage extremely bad coding habits. 

### Results
Please report the results of each of your methods in your report. While we only use AUC on Kaggle, please also report **TPR@FPR=0.1**. Include all your results in a table. A template is provided below for your reference. 
| Method           | AUC  | TPR@FPR=0.1 |     
| :----------------: | :-----: | :----------: |  
| Loss | 0.51 |   0.12      |    
| Zlib Entropy | 0.58 | 0.18 | 

### Discussions
Discuss how each of your methods works. You can try to discuss the pros and cons of each method and/or conduct error analysis. Also discuss how these methods can be improved. 

### Contributions
In your `Contributions` section, add a subsection `Milestone5`. Here each team member must write down their individual contributions to milestone 2. In addition to describing what you have done, you also need to specify the percentage of contributions in this week. **Within a team, the percentage of indiviual contributions must sum to 1.**

## Literature review
rubric={reasoning:10}  

You must read and summarize at least 2 research papers related to this task. These research papers could be selected from the references of the official task page or from credible sources like [ACL Anthology](https://aclanthology.org/), where you can find all of the top-tier publications in NLP. Papers from arXiv, ICML, ICLR, NeurIPS and other machine learning conferences are also acceptable, provided that 1) they are of high quality; 2) they are relevant and contain a significant amount of technical content. You need to find those papers on your own and preferably they should be published within 3 years (after 2021). **Please don't include technical blogs.** Summarize these research papers in your progress report. Use a paragragh for each paper. You need to answer the following questions:
 - What is the main task this paper tries to solve?
 - What is the dataset used in this paper?
 - What is the model used in this paper?
 - What is the main contribution of this paper?
**Please also cite these research papers. **

## Optional
rubric={reasoning:5}  
Teams that rank among the top positions on the leaderboard will receive extra credits according to their ranking.  
1st: A+  
2nd: A  
3rd: A-  
4th: B  
These only applied to 5% of your final grade.
