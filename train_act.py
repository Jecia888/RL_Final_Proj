"""Train ACT from collected demonstrations."""

if __name__ == "__main__":
    from shared.launch import ensure_torch
    ensure_torch()
    from shared.act_training import main
    main()
