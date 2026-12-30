"""Architecture of both independent REG decoders."""

MODEL_CONFIG = {
    "decoder": {
        "type": "VisualDenstanglingPrototype",
        "num_queries": 1,
        "query_dim": 256,
        "return_intermediate": True,
        "num_extra_layers": 1,
        "extra_layer": {
            "type": "DiscriminativeFeatEncLayer",
            "d_model": 256,
            "img_query_with_pos": False,
            "img2text_attn_args": {
                "type": "MultiheadAttention",
                "embed_dim": 256,
                "num_heads": 8,
                "dropout": 0.1,
            },
            "discrimination_coef_settings": {
                "text_proj": {
                    "input_dim": 256,
                    "hidden_dim": 256,
                    "output_dim": 256,
                    "num_layers": 1,
                },
                "img_proj": {
                    "input_dim": 256,
                    "hidden_dim": 256,
                    "output_dim": 256,
                    "num_layers": 1,
                },
                "scale": 1.0,
                "sigma": 0.5,
                "pow": 2.0,
            },
        },
    }
}
