import tensorflow as tf

encoder_outputs = tf.random.uniform((4,5))
print("Encoder outputs:\n",encoder_outputs)

query = tf.random.uniform((5,))
print("Query vector:\n",query)

scores = tf.reduce_sum(encoder_outputs * query, axis=1)
print("\nAttention Scores:\n", scores)

weights = tf.nn.softmax(scores)
print("\nAttention Weights:\n", weights)
print("Sum of weights (should be 1):", tf.reduce_sum(weights).numpy())