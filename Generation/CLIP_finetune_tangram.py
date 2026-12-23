"""Fine-tune CLIP with generated Tangram targets."""

if __package__:
    from .clip_training import main
else:
    from clip_training import main


if __name__ == "__main__":
    main("tangram")
