import streamlit as st
import nltk
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 1: Download NLP resources

for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
    nltk.download(resource, quiet=True)


# STEP 2: AIML FAQ DATASET

faqs = [

    {
        "question": "What is Artificial Intelligence?",
        "answer": "Artificial Intelligence (AI) is a branch of computer science that enables machines to perform tasks that normally require human intelligence, such as learning, reasoning and problem-solving."
    },

    {
        "question": "What is Machine Learning?",
        "answer": "Machine Learning (ML) is a subset of Artificial Intelligence that enables computers to learn patterns from data and make predictions or decisions without being explicitly programmed for every task."
    },

    {
        "question": "What is the difference between AI and ML?",
        "answer": "AI is the broader concept of making machines intelligent, whereas ML is a subset of AI that allows machines to learn from data."
    },

    {
        "question": "What is Deep Learning?",
        "answer": "Deep Learning is a subset of Machine Learning that uses artificial neural networks with multiple layers to learn complex patterns from large amounts of data."
    },

    {
        "question": "What is Natural Language Processing?",
        "answer": "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret and generate human language."
    },

    {
        "question": "What is Computer Vision?",
        "answer": "Computer Vision is a field of AI that enables computers to understand and analyze images and videos."
    },

    {
        "question": "What is a dataset?",
        "answer": "A dataset is a collection of related data used to train, test and evaluate machine learning models."
    },

    {
        "question": "What is a feature in Machine Learning?",
        "answer": "A feature is an individual input variable or attribute used by a machine learning model to make predictions."
    },

    {
        "question": "What is a label in Machine Learning?",
        "answer": "A label is the target value or output that a supervised machine learning model learns to predict."
    },

    {
        "question": "What is a machine learning model?",
        "answer": "A machine learning model is a mathematical representation learned from training data that can make predictions or decisions on new data."
    },

    {
        "question": "What is supervised learning?",
        "answer": "Supervised learning is a type of machine learning in which a model is trained using labeled data containing inputs and their correct outputs."
    },

    {
        "question": "What is unsupervised learning?",
        "answer": "Unsupervised learning is a type of machine learning in which a model finds hidden patterns or groups in unlabeled data."
    },

    {
        "question": "What is reinforcement learning?",
        "answer": "Reinforcement learning is a machine learning approach where an agent learns by interacting with an environment and receiving rewards or penalties."
    },

    {
        "question": "What is classification?",
        "answer": "Classification is a supervised learning task that predicts a category or class, such as spam or not spam."
    },

    {
        "question": "What is regression?",
        "answer": "Regression is a supervised learning technique used to predict continuous numerical values, such as house prices or temperature."
    },

    {
        "question": "What is clustering?",
        "answer": "Clustering is an unsupervised learning technique that groups similar data points together based on their characteristics."
    },

    {
        "question": "What is the difference between classification and regression?",
        "answer": "Classification predicts categories or classes, whereas regression predicts continuous numerical values."
    },

    {
        "question": "What is a training dataset?",
        "answer": "A training dataset is the portion of data used by a machine learning algorithm to learn patterns and relationships."
    },

    {
        "question": "What is a testing dataset?",
        "answer": "A testing dataset is a separate portion of data used to evaluate how well a trained model performs on unseen examples."
    },

    {
        "question": "What is overfitting?",
        "answer": "Overfitting occurs when a model learns the training data too closely, including noise, and performs poorly on new unseen data."
    },

    {
        "question": "What is underfitting?",
        "answer": "Underfitting occurs when a model is too simple to learn the important patterns in the training data."
    },

    {
        "question": "What is accuracy?",
        "answer": "Accuracy measures the proportion of total predictions that a classification model gets correct."
    },

    {
        "question": "What is precision?",
        "answer": "Precision measures how many of the instances predicted as positive are actually positive."
    },

    {
        "question": "What is recall?",
        "answer": "Recall measures how many of the actual positive instances are correctly identified by the model."
    },

    {
        "question": "What is an F1 score?",
        "answer": "F1 score is the harmonic mean of precision and recall. It is useful when balancing both metrics."
    },

    {
        "question": "What is a confusion matrix?",
        "answer": "A confusion matrix is a table used to evaluate a classification model by comparing actual and predicted classes."
    },

    {
        "question": "What is an algorithm in Machine Learning?",
        "answer": "A machine learning algorithm is a method or procedure that learns patterns from data to make predictions or decisions."
    },

    {
        "question": "What is Linear Regression?",
        "answer": "Linear Regression is a supervised learning algorithm used to predict continuous values by finding a linear relationship between input and output variables."
    },

    {
        "question": "What is Logistic Regression?",
        "answer": "Logistic Regression is a supervised learning algorithm commonly used for classification. It estimates the probability of a class using a logistic function."
    },

    {
        "question": "What is a Decision Tree?",
        "answer": "A Decision Tree is a supervised learning algorithm that makes predictions using a tree-like structure of questions and decisions."
    },

    {
        "question": "What is Random Forest?",
        "answer": "Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting."
    },

    {
        "question": "What is K Nearest Neighbors?",
        "answer": "K Nearest Neighbors (KNN) is an algorithm that predicts the class or value of a new data point based on its nearest neighboring data points."
    },

    {
        "question": "What is Support Vector Machine?",
        "answer": "Support Vector Machine (SVM) is a supervised learning algorithm that finds an optimal decision boundary to separate different classes."
    },

    {
        "question": "What is K Means Clustering?",
        "answer": "K-Means is an unsupervised learning algorithm that divides data into K clusters based on the similarity of data points to cluster centroids."
    },

    {
        "question": "What is Naive Bayes?",
        "answer": "Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem that assumes features are conditionally independent given the class."
    },

    {
        "question": "What is a neural network?",
        "answer": "A neural network is a machine learning model inspired by the human brain. It consists of interconnected artificial neurons arranged in layers."
    },

    {
        "question": "What is an activation function?",
        "answer": "An activation function determines the output of a neuron and introduces non-linearity into a neural network."
    },

    {
        "question": "What is a CNN?",
        "answer": "Convolutional Neural Network (CNN) is a deep learning architecture commonly used for image recognition and computer vision tasks."
    },

    {
        "question": "What is an RNN?",
        "answer": "Recurrent Neural Network (RNN) is a neural network designed to process sequential data by maintaining information from previous inputs."
    },

    {
        "question": "What is an epoch?",
        "answer": "An epoch is one complete pass of the entire training dataset through a machine learning model during training."
    },

    {
        "question": "What is a learning rate?",
        "answer": "Learning rate is a hyperparameter that controls how much a model's parameters are updated during training."
    },

    {
        "question": "What is gradient descent?",
        "answer": "Gradient Descent is an optimization algorithm that minimizes a model's loss by repeatedly updating its parameters in the direction of the negative gradient."
    },

    {
        "question": "What is a loss function?",
        "answer": "A loss function measures the difference between a model's predicted output and the actual output."
    },

    {
        "question": "What is Python used for in AI and ML?",
        "answer": "Python is widely used in AI and ML because it provides libraries and tools for data processing, model training, visualization and deployment."
    },

    {
        "question": "What is NumPy?",
        "answer": "NumPy is a Python library used for numerical computing, array operations and mathematical calculations."
    },

    {
        "question": "What is Pandas?",
        "answer": "Pandas is a Python library used for data manipulation, cleaning and analysis through structures such as DataFrames."
    },

    {
        "question": "What is Scikit Learn?",
        "answer": "Scikit-learn is a Python machine learning library that provides algorithms and tools for preprocessing, model training and evaluation."
    },

    {
        "question": "What is TensorFlow?",
        "answer": "TensorFlow is an open-source machine learning framework used to build and train machine learning and deep learning models."
    },

    {
        "question": "What is PyTorch?",
        "answer": "PyTorch is an open-source deep learning framework used for building and training neural networks."
    },

    {
        "question": "What are real world applications of AI?",
        "answer": "AI is used in healthcare, banking, education, recommendation systems, autonomous vehicles, fraud detection, virtual assistants and image recognition."
    }

]


# STEP 3: Initialize NLP tools

stop_words = set(stopwords.words('english'))

# Keep negation words because they can change meaning
stop_words.discard('not')
stop_words.discard('no')

lemmatizer = WordNetLemmatizer()


# STEP 4: Text preprocessing

def preprocess(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = word_tokenize(text)

    cleaned_words = []

    for word in tokens:

        if word not in stop_words:

            word = lemmatizer.lemmatize(word)

            cleaned_words.append(word)

    return " ".join(cleaned_words)


# STEP 5: Convert FAQ questions into TF-IDF vectors

faq_questions = [
    preprocess(faq["question"])
    for faq in faqs
]

vectorizer = TfidfVectorizer(ngram_range=(1, 2))

faq_vectors = vectorizer.fit_transform(faq_questions)


# STEP 6: Find the best matching FAQ

def get_answer(user_question):

    processed_question = preprocess(user_question)

    if not processed_question.strip():
        return "Please enter a valid AI or ML question."

    user_vector = vectorizer.transform([processed_question])

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match_index = similarity_scores.argmax()

    best_score = similarity_scores[0][best_match_index]

    if best_score < 0.15:
        return "Sorry, I couldn't find a relevant answer. Please ask an AI or ML related question."

    return faqs[best_match_index]["answer"]


# STEP 7: Create chatbot interface

st.set_page_config(
    page_title="AI & ML FAQ Chatbot",
    page_icon="🤖"
)

st.title("🤖 AI & ML FAQ Chatbot")

st.write(
    "Welcome! Ask me questions about Artificial Intelligence, "
    "Machine Learning, Deep Learning, NLP and more."
)

st.caption(f"Knowledge base: {len(faqs)} FAQs")

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Get user question

user_input = st.chat_input("Ask an AI or ML question...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    response = get_answer(user_input)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()