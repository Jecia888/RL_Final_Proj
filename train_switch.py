"""Train or evaluate the frozen-vision ACT/expert switch."""

if __name__ == "__main__":
    from shared.launch import ensure_torch
    ensure_torch()
    from shared.switch_training import main
    main()
