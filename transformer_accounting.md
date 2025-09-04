Consider GPT-2 XL, which has the following configuration:

vocab_size = 50257

context_length = 1024

num_layers = 48

d_model = 1600

num_heads = 25

d_ff = 6400

Suppose we constructed our model using this configuration.  How many trainable parameterswould our model have? Assuming each parameter is represented using single-precision floatingpoint, how much memory is required to just load this model?

### How many trainable params would our model have?

* token embedding
  * vocab_size x d_model = 50257 x 1600 = 80,411,200
* transformer_lm(num_layers * transformer_block)
  * single transformer_block's params：
    * RMSNorm1: d_model = 1600
    * MultiheadAttention:
      * q,k,v,o_proj = 4 x d_model x d_model = 4 x 1600 x 1600 = 10,240,000
    * RMSNorm2: d_model = 1600
    * FeedForward: w1,2,3 = 3 x d_model x d_ff = 3 x 1600 x 6400 = 30,720,000
    * total of singel transformer_block's params：1600 + 10240000 + 1600 + 30720000 = 40,963,200
  * all layer total: num_layers x 40963200 = 48 x 40963200 = 1,966,233,600
* Norm
  * d_model = 1600
* output embedding
  * d_model x vocab_size = 80411200
* Total: 80411200 + 1966233600 + 1600 + 80411200 = 2,127,057,600

Total params：2,127,057,600

### how much memory is required to just load this model(single precision)

2127057600 x 4Bytes = 7.9GB

### Identify the matrix multiplies required to complete a forward pass of our GPT-2 XL-shaped model. How many FLOPs do these matrix multiplies require in total? Assume that our input sequence has context_length tokens.

* token embedding: 0
* transformer_lm(num_layers x transformer_block):
  * single transformer_block's matrix multiplies:
    * RMSNorm1 : 0
    * MHA:
      * q,k,v,o_proj = 4 x 2 x context_length x d_model^2 = 20,971,520,000
      * q,k_rope = 0
      * softmax(QK^T/sqrt(d_model)) = n_heads x (2 x context_length^2 x d_model / n_heads) = 3,355,443,200
      * attn_score @ V = 2 x context_length^2 x d_model  = 3,355,443,200
    * RMSNorm2: 0
    * FeedForward: w1,2,3 = 3 x 2 x context_length x d_model x d_ff = 62,914,560,000
  * single transformer_block = 90,596,966,400
  * total = num_layers x 9059696400 = 4,348,654,387,200
* norm = 0
* output embedding = 2 x context_length x d_model x vocab_size = 164,682,137,600

Total = 4,348,654,387,200 + 164,682,137,600 = 4,513,336,524,800


### Based on your analysis above, which parts of the model require the most FLOPs

Transformer
