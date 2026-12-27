"""Tiny random Gemma 3 and Qwen3-VL models, for tests only."""


def tiny(family):
    import torch
    torch.manual_seed(0)
    if family == "gemma":
        from transformers import Gemma3Config, Gemma3ForConditionalGeneration
        c = Gemma3Config(
            text_config=dict(vocab_size=300, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=7, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, sliding_window=64),
            vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, image_size=56, patch_size=14),
            mm_tokens_per_image=4, image_token_index=250, boi_token_index=251,
            eoi_token_index=252)
        ids = torch.tensor([[2, 5, 6, 251, 250, 250, 250, 250, 252, 7]])
        model = Gemma3ForConditionalGeneration(c).eval()
        # starts at zero in the library, which would make the model blind
        torch.nn.init.normal_(model.model.multi_modal_projector.mm_input_projection_weight)
        return model, {
            "input_ids": ids, "attention_mask": torch.ones_like(ids),
            "token_type_ids": (ids == 250).long(), "pixel_values": torch.randn(1, 3, 56, 56)}
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    c = Qwen3VLConfig(
        text_config=dict(vocab_size=300, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, rope_parameters={"rope_type": "default",
                                                      "mrope_section": [2, 1, 1],
                                                      "rope_theta": 10000.0}),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=3, num_heads=4,
                           out_hidden_size=32, patch_size=14, deepstack_visual_indexes=[0, 1],
                           num_position_embeddings=16),
        image_token_id=250, vision_start_token_id=251, vision_end_token_id=252)
    ids = torch.tensor([[5, 251] + [250] * 6 + [252, 7]])
    return Qwen3VLForConditionalGeneration(c).eval(), {
        "input_ids": ids, "attention_mask": torch.ones_like(ids),
        "pixel_values": torch.randn(24, 3 * 2 * 14 * 14),
        "image_grid_thw": torch.tensor([[1, 4, 6]]), "mm_token_type_ids": (ids == 250).long()}
