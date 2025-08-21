#!/usr/bin/env python
# coding: utf-8

# In[4]:


import sklearn 


# In[16]:


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample sentences

documents_str = [
    "The cat sat on the mat.",
    "A dog sat on the mat.",
    "The bird flew over the tree."
]

# Initialize the TfidfVectorizer
vectorizer = TfidfVectorizer()

#Fit and transform the documents to compute the TF-IDF matrix
tfidf_matrix = vectorizer.fit_transform(documents_str)
tfidf_matrix.todense()[0]


# In[6]:


# Compute cosine similarity between all pairs of sentences
cos_sim_matrix = cosine_similarity(tfidf_matrix)
cos_sim_matrix


# In[12]:


#Show the cosine similarity matrix
import pandas as pd
cos_sim_df = pd.DataFrame(cos_sim_matrix, columns=['sentence 01', 'sentence 02', 'sentence 03'], index=['sentence 01', 'sentence 02', 'sentence 03'])
cos_sim_df


# In[13]:


tfidf_matrix[0]


# In[14]:


# tfidf_matrix[0] donne une représentation sparce , c'est pour ça on ajoute la fonction todence() 
#"The cat sat on the mat.",
tfidf_matrix[0].todense()


# In[ ]:




