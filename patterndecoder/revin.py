# pylint: disable=E1101
"""
Reversible instance normalization (RevIN; Kim et al., 2022) around a model.
Neural forecasters tend to pull their forecasts towards the level of their
training data, which hurts on series whose level moves. RevIN normalizes the
series input of each window by the window's own mean and standard deviation,
applies a learnable affine transform, and maps the forecasts back with the same
statistics, so that the wrapped model learns deviations from the level of the
window and its forecasts follow that level. Only the series feature (the first
input column) is normalized; other features stay as they are. Enabled with
``revin: true`` in the config; the neural models of the segment confirmation
study (patterndecoder/segment_confirmation.py) use it.
"""

import tensorflow as tf

EPSILON = 1e-5


class RevIN(tf.keras.Model):  # pylint: disable=too-many-ancestors
    """
    Wraps a forecasting model with reversible instance normalization.

    Args:
        model (tf.keras.Model): The wrapped model; it receives the normalized
            inputs and keeps its name, which the checkpoint files use.
    """

    def __init__(self, model, **kwargs):
        kwargs.setdefault("name", model.name)
        super().__init__(**kwargs)
        self.inner = model
        self.gamma = self.add_weight(name="revin_gamma", shape=(), initializer="ones")
        self.beta = self.add_weight(name="revin_beta", shape=(), initializer="zeros")

    def call(self, inputs, training=False):
        """Normalizes the series input, runs the model and maps its forecasts back."""
        series = inputs[..., :1]
        mean = tf.reduce_mean(series, axis=1, keepdims=True)
        std = tf.math.reduce_std(series, axis=1, keepdims=True) + EPSILON
        normalized = (series - mean) / std * self.gamma + self.beta
        outputs = self.inner(tf.concat([normalized, inputs[..., 1:]], axis=-1), training=training)
        outputs = (outputs - self.beta) / (self.gamma + EPSILON)
        return outputs * std[:, 0, :] + mean[:, 0, :]

    def get_config(self):
        """
        Describes the wrapper and the wrapped model. As for TransformerBlock,
        Keras needs it to write the checkpoints; the project only reloads weights.
        """
        return {
            "name": self.name,
            "trainable": self.trainable,
            "model": self.inner.get_config(),
        }
