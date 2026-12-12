# -*- coding: utf-8 -*-
"""
Created on 20/02/2018
@author: Giuliano
"""
# vae

import numpy as np
import keras.backend as K
import dataloader as dl
import model as vae
import random
from keras import callbacks


class Compiler:

    batch_size = 100
    original_dim = 250
    epochs = 5

    def __init__(self, names, generate = False, max_len = 250):
        self.generate = generate
        self.vae = vae.Vae(self.generate, max_len)
        self.x_train = None
        self.x_valid = None
        self.x_test = None

        self.board = callbacks.TensorBoard(log_dir = 'log', histogram_freq = 0.5,
                                           batch_size = 100, write_graph = True,
                                           write_grads = True, write_images = True,
                                           embeddings_freq = 1,
                                           embeddings_layer_names = ['BiDir',
                                                                     'mean',
                                                                     'log_sigma',
                                                                     'state_init',
                                                                     'Dec_RNN',
                                                                     'mdn'])
        self.load_dataset(names)

    def load_dataset(self, names):
        for name in names:
            dataset = np.load("Dataset/" + name + ".full.npz", encoding = 'bytes')
            if self.x_train is None:
                self.x_train = dataset["train"]
                self.x_valid = dataset["valid"]
                self.x_test = dataset["test"]
            else:
                self.x_train = np.concatenate((self.x_train, dataset["train"]))
                self.x_valid = np.concatenate((self.x_valid, dataset["valid"]))
                self.x_test = np.concatenate((self.x_test, dataset["test"]))

        self.x_train = dl.DataLoader(self.x_train, self.batch_size,
                                     random_scale_factor = 0.15, augment_stroke_prob = 0.1)
        normal_scale_factor = self.x_train.calculate_normalizing_scale_factor()
        self.x_train.normalize(normal_scale_factor)

        self.x_valid = dl.DataLoader(self.x_valid, self.batch_size)
        self.x_valid.normalize(normal_scale_factor)

        self.x_test = dl.DataLoader(self.x_test, self.batch_size)
        self.x_test.normalize(normal_scale_factor)

    def set_batches(self):
        batches = None
        val_batches = None
        for i in range(100):
            a, b, c = self.x_train.get_batch(i)
            if batches is None:
                batches = b
            else:
                batches = np.append(batches, b, axis = 0)

        for i in range(50):
            a, b, c = self.x_valid.get_batch(i)
            if val_batches is None:
                val_batches = b
            else:
                val_batches = np.append(val_batches, b, axis = 0)

        return batches, val_batches

    def load_weights(self):
        try:
            if not self.generate:
                self.vae.vae.load_weights("weights/vae_2000")
            else:
                self.vae.vae.load_weights("weights/vae_2000", by_name = True)
            print("Loaded weights from file")
        except IOError:
            print("Weights not found")

    def fit_all_sets(self):
        self.load_weights()

        batches, val_batches = self.set_batches()

        self.vae.vae.fit(batches, batches, batch_size = self.batch_size,
                         epochs = self.epochs, validation_data = (val_batches, val_batches),
                         callbacks = [self.board])
        self.vae.vae.save_weights("vae", True)

    def fit_eacn_batch(self):
        self.load_weights()

        for step in range(1000000):
            a, b, c = self.x_train.random_batch()
            a_, b_, c_ = self.x_valid.random_batch()
            loss = self.vae.vae.fit(b, b, verbose = 0, batch_size = self.batch_size,
                                    epochs = 1, validation_data = (b_, b_),
                                    callbacks = [self.board])
            print("Step: %d, total_loss: %.5f, "
                  "acc: %.5f, val_loss: %.5f, "
                  "lr: %.5f, kl_weight: %.4f" % (step, loss.history['loss'][-1],
                                                 loss.history['acc'][-1],
                                                 loss.history['val_loss'][-1],
                                                 K.get_value(self.vae.vae.optimizer.lr),
                                                 self.vae.loss_weight))
            if step % 500 == 0 and step > 0:
                self.vae.vae.save_weights("weights/vae_" + str(step), True)

            self.vae.update_weight(step)


def adjust_temp(pi_pdf, temp):
    pi_pdf = np.log(pi_pdf + 1e-8) / (temp + 1e-8)
    pi_pdf -= pi_pdf.max()
    pi_pdf = np.exp(pi_pdf)
    pi_pdf /= pi_pdf.sum()
    return pi_pdf


def get_pi_idx(x, pdf, temp=1.0, greedy=False):
    """Samples from a pdf, optionally greedily."""
    if greedy:
        return np.argmax(pdf)
    pdf = adjust_temp(np.copy(pdf), temp)
    accumulate = 0
    for i in range(0, pdf.size):
        accumulate += pdf[i]
        if accumulate >= x:
            return i
    print('Error with sampling ensemble.')
    return -1


def sample_gaussian_2d(mu1, mu2, s1, s2, rho, temp=1.0, greedy=False):
    if greedy:
        return mu1, mu2
    mean = [mu1, mu2]
    print(mean)
    s1 *= temp * temp
    s2 *= temp * temp
    cov = [[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]]
    print(cov)
    x = np.random.multivariate_normal(mean, cov, 1)
    return x[0][0], x[0][1]


# TODO check why end of sketch comes too soon/randomly
def sample(model, seq_len=250, temperature=1.0, greedy_mode=False,
           z=None):
    """Samples a sequence from a pre-trained model."""

    prev_x = np.zeros((1, 1, 5), dtype=np.float32)
    prev_x[0, 0, 2] = 1
    if z is None:
        z = np.random.randn(1, 128)

    strokes = np.zeros((seq_len, 5), dtype=np.float32)
    mixture_params = []
    greedy = False
    temp = 1.0

    for i in range(seq_len):
        print(i)

        sample = model.predict([z, prev_x])

        sample = K.reshape(sample, [1, -1])

        o_pi, o_mu1, o_mu2, o_sigma1, o_sigma2, o_corr, out_q, o_pen = vae.get_mixture_coef(sample)

        if i < 0:
            greedy = False
            temp = 1.0
        else:
            greedy = greedy_mode
            temp = temperature

        idx = get_pi_idx(random.random(), K.eval(o_pi[0]), temp, greedy)

        idx_eos = get_pi_idx(random.random(), K.eval(o_pen[0]), temp, greedy)
        eos = [0, 0, 0]
        eos[idx_eos] = 1

        next_x1, next_x2 = sample_gaussian_2d(K.eval(o_mu1[0][idx]), K.eval(o_mu2[0][idx]),
                                              K.eval(o_sigma1[0][idx]), K.eval(o_sigma2[0][idx]),
                                              K.eval(o_corr[0][idx]), np.sqrt(temp), greedy)

        strokes[i, :] = [next_x1, next_x2, eos[0], eos[1], eos[2]]

        params = [
            o_pi[0], o_mu1[0], o_mu2[0], o_sigma1[0], o_sigma2[0], o_corr[0],
            o_pen[0]
        ]

        mixture_params.append(params)

        prev_x = np.zeros((1, 1, 5), dtype=np.float32)
        prev_x[0][0] = np.array(
            [next_x1, next_x2, eos[0], eos[1], eos[2]], dtype=np.float32)

    return strokes, mixture_params


def draw(generate = True):
    decoder = Compiler(["cat", "flying_saucer"], generate, 1)
    decoder.load_weights()

    z = None
    if not generate:
        encoder = Compiler(["cat", "flying_saucer"])
        encoder.load_weights()
        stroke = encoder.x_train.random_sample()
        stroke = dl.to_big_strokes(stroke)
        stroke = np.reshape(stroke, [1, stroke.shape[0], stroke.shape[1]])
        z = K.eval(encoder.vae.sampling(encoder.vae.encoder.predict(stroke)))

    stroke_, m = sample(decoder.vae.vae, 30, 1, False, z)

    print(stroke_)
    print(stroke_.shape[:])
    stroke_ = dl.to_normal_strokes(stroke_)
    print(stroke_)
    dl.draw_strokes(stroke_)


model = Compiler(["cat", "flying_saucer"])
model.fit_eacn_batch()

# draw(False)
