from transformers import BertTokenizer
from datasets import load_dataset
import numpy as np
from keras.models import Model
import keras
from keras.layers import Input, LSTM, Dense, GRU, Embedding, Bidirectional, Add
import tensorflow as tf
from keras_hub.layers import PositionEmbedding
import warnings

warnings.filterwarnings("ignore", message=".*does not support masking.*")


#note: relu was not used in layers because it caused the LSTM to blow up. 

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
tr_dataset = load_dataset("stanfordnlp/imdb", split="train")

tr_dataset = tr_dataset.shuffle(seed=0)

maxlen = 256

epochnum = 6

train_tokenized = tokenizer(tr_dataset["text"][:4000],max_length=maxlen, truncation=True,padding="max_length", return_tensors="np")

train_x = train_tokenized["input_ids"]

train_y = np.array(tr_dataset["label"][:4000])

embSize = 32

te_dataset = load_dataset("stanfordnlp/imdb", split="test")
te_dataset = te_dataset.shuffle(seed=0)
test_tokenized = tokenizer(te_dataset["text"][:4000], max_length=maxlen, truncation=True, padding="max_length", return_tensors="np")
test_x = test_tokenized["input_ids"]
test_y = np.array(te_dataset["label"][:4000])


scores = {}

#--------------------------------------------------
# RNN Model 1: 3 BiGRU layers + positional embedding
#--------------------------------------------------
keras.utils.set_random_seed(0)
inp = Input(shape=(maxlen,))
x = Embedding(input_dim=30522,output_dim=embSize, mask_zero = True)(inp)

x = Add()([x, PositionEmbedding(sequence_length=maxlen)(x)])

x = Bidirectional(GRU(50, return_sequences=True))(x)
x = Bidirectional(GRU(50, return_sequences=True))(x)
x = Bidirectional(GRU(50))(x)

x = Dense(128, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inp, outputs=output)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(train_x, train_y, epochs=epochnum, verbose=2)
scores["1: 3x BiGRU + pos emb"] = model.evaluate(test_x, test_y, verbose=2)

#-------------------------------------------------
# RNN Model 2: 1 BiGRU layer + positional embedding
# how much does number of BgGRU layers affect score?
#-------------------------------------------------
keras.utils.set_random_seed(0)
inp = Input(shape=(maxlen,))
x = Embedding(input_dim=30522,output_dim=embSize, mask_zero = True)(inp)

x = Add()([x, PositionEmbedding(sequence_length=maxlen)(x)])

x = Bidirectional(GRU(50))(x)

x = Dense(128, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inp, outputs=output)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(train_x, train_y, epochs=epochnum, verbose=2)
scores["2: 1x BiGRU + pos emb"] = model.evaluate(test_x, test_y, verbose=2)

#-----------------------------------------------------
# RNN Model 3: 3 BiGru layers + NO positional encoding
#-----------------------------------------------------
keras.utils.set_random_seed(0)
inp = Input(shape=(maxlen,))
x = Embedding(input_dim=30522,output_dim=embSize, mask_zero = True)(inp)

x = Bidirectional(GRU(50, return_sequences=True))(x)
x = Bidirectional(GRU(50, return_sequences=True))(x)
x = Bidirectional(GRU(50))(x)

x = Dense(128, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inp, outputs=output)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(train_x, train_y, epochs=epochnum, verbose=2)
scores["3: 3x BiGRU NO pos emb"] = model.evaluate(test_x, test_y, verbose=2)

#---------------------------------------------
# RNN model 4: 1 BiLSTM layer + pos embedding
#---------------------------------------------
keras.utils.set_random_seed(0)
inp = Input(shape=(maxlen,))
x = Embedding(input_dim=30522,output_dim=embSize, mask_zero = True)(inp)

x = Add()([x, PositionEmbedding(sequence_length=maxlen)(x)])

x = Bidirectional(LSTM(50))(x)

x = Dense(128, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inp, outputs=output)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(train_x, train_y, epochs=epochnum, verbose=2)
scores["4: 1x BiLSTM + pos emb"] = model.evaluate(test_x, test_y, verbose=2)



print("\n[test loss, test accuracy]")
for name, s in scores.items():
    print(name, s)

