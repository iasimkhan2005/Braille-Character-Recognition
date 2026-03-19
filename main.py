from imageprocess import extract_braille_patterns



def main():
    image_path = "Braille.png"

    all_patterns = extract_braille_patterns(image_path)

    print("=== Braille Binary Patterns ===")
    for line_no, line in enumerate(all_patterns, start=1):
        print(f"Line {line_no}:")
        for cell_no, pattern in enumerate(line, start=1):
            print(f"  Cell {cell_no}: {pattern}")

   


if __name__ == "__main__":
    main()