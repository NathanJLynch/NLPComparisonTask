from transformers import BertTokenizer
from datasets import load_dataset
import numpy as np
from keras.models import Model
from keras.layers import Input, Dense, GRU, Embedding, Bidirectional, LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D, Add
import tensorflow as tf

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
tr_dataset = load_dataset("stanfordnlp/imdb", split="train")

tr_dataset = tr_dataset.shuffle(seed=0)

maxlen = 512

train_tokenized = tokenizer(tr_dataset["text"][:1000],max_length=maxlen, truncation=True,padding="max_length", return_tensors="np")

train_x = train_tokenized["input_ids"]

train_y = np.array(tr_dataset["label"][:1000])

embSize = 128

te_dataset = load_dataset("stanfordnlp/imdb", split="test")
te_dataset = te_dataset.shuffle(seed=0)
test_tokenized = tokenizer(te_dataset["text"][:1000], max_length=maxlen, truncation=True, padding="max_length", return_tensors="np")
test_x = test_tokenized["input_ids"]
test_y = np.array(te_dataset["label"][:1000])

inp = Input(shape=(maxlen,))
x = Embedding(input_dim=30522,output_dim=embSize)(inp)

positions = tf.range(maxlen)
pos_embedding = Embedding(input_dim=maxlen,output_dim=embSize)(positions)

x = x + pos_embedding

x = Bidirectional(GRU(50, activation="relu", return_sequences=True))(x)
x = Bidirectional(GRU(50, activation="relu", return_sequences=True))(x)
x = Bidirectional(GRU(50, activation="relu"))(x)


s = MultiHeadAttention(4,embSize//4)(query=x,key=x,value=x)
x = LayerNormalization()(Add()([s,x]))
x = GlobalAveragePooling1D()(x)


x = Dense(128,activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inp, outputs=output)

model.compile(optimizer="adam", loss="binary_crossentropy",metrics=["accuracy"])

history = model.fit(train_x, train_y, epochs=10, verbose=2)

score = model.evaluate(test_x, test_y, verbose=2)

print(score)