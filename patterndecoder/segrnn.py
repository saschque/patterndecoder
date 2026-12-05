# pylint: disable=no-member, too-many-ancestors
# pylint: disable=too-many-instance-attributes, too-few-public-methods
"""
SegRNN (Lin et al. 2023, "SegRNN: Segment Recurrent Neural Network for
Long-Term Time Series Forecasting"): a GRU that reads segments of the window
instead of single steps, without attention. It is the attention-free control of
PatternDecoderSeg in the segment confirmation study
(patterndecoder/segment_confirmation.py, models/benchmarks/segrnn.yaml).
"""

import tensorflow as tf

from patterndecoder.embedding import segments
from patterndecoder.transformer import TransformerBlock


class SegRNNBlock(tf.keras.Model):
    """
    SegRNN with parallel multi-step forecasting, the variant of the paper.

    The window is cut into segments of ``segment_length`` steps, a dense layer
    with ReLU embeds each segment, and a GRU of width ``d_model`` reads the
    segments. Each segment of the forecast starts from the GRU's final state:
    the GRU takes one more step, with a learned embedding of the position of
    that segment (and one of the series) as its input, and a dense layer maps
    its output, after dropout, to the steps of the segment. All segments of the
    forecast are computed in parallel from the same state. The forecast horizon
    must be a multiple of the segment length. The paper subtracts the last
    value of the window; here RevIN normalizes the window, as for the other
    models of the study.

    Args:
        params (dict): Configuration with d_model, segment_length,
            forecast_horizon and dropout.
        attn: Attention specification of the other models; SegRNN has no
            attention and only keeps it for its config.
        name (str): Model name.
    """

    def __init__(self, params, attn, name, **kwargs):
        super().__init__(name=name, **kwargs)
        self.params = params
        self.attn = attn
        d_model = int(params["d_model"])
        self.segment_length = int(params["segment_length"])
        self.output_segments = int(params["forecast_horizon"]) // self.segment_length
        if self.output_segments * self.segment_length != int(params["forecast_horizon"]):
            raise ValueError("The forecast horizon must be a multiple of the segment length")
        self.embedding = tf.keras.layers.Dense(d_model, activation="relu")
        self.rnn = tf.keras.layers.GRU(d_model)
        normal = tf.keras.initializers.RandomNormal(stddev=1.0)
        self.position = self.add_weight(
            name="position", shape=(self.output_segments, d_model // 2), initializer=normal
        )
        self.channel = self.add_weight(
            name="channel", shape=(1, d_model - d_model // 2), initializer=normal
        )
        self.dropout = tf.keras.layers.Dropout(params["dropout"])
        self.projection = tf.keras.layers.Dense(self.segment_length)

    def call(self, inputs, training=True):
        """
        Forecasts from inputs of shape (batch_size, window_size, n_features)
        with window_size a multiple of segment_length; returns the forecasts,
        of shape (batch_size, forecast_horizon).
        """
        batch = tf.shape(inputs)[0]
        state = self.rnn(self.embedding(segments(inputs, self.segment_length)), training=training)
        queries = tf.concat(
            [self.position, tf.repeat(self.channel, self.output_segments, axis=0)], axis=-1
        )
        # one sequence of a single step per forecast segment: (batch * segments, 1, d_model)
        queries = tf.reshape(
            tf.tile(queries[None], (batch, 1, 1)),
            (batch * self.output_segments, 1, queries.shape[-1]),
        )
        outputs = self.rnn(
            queries, initial_state=tf.repeat(state, self.output_segments, axis=0),
            training=training,
        )
        forecasts = self.projection(self.dropout(outputs, training=training))
        return tf.reshape(forecasts, (batch, self.output_segments * self.segment_length))

    get_config = TransformerBlock.get_config
