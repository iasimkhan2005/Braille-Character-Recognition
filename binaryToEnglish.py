braille_map = {
    (1,0,0,0,0,0): 'a', (1,1,0,0,0,0): 'b', (1,0,0,1,0,0): 'c', (1,0,0,1,1,0): 'd', (1,0,0,0,1,0): 'e',
    (1,1,0,1,0,0): 'f', (1,1,0,1,1,0): 'g', (1,1,0,0,1,0): 'h', (0,1,0,1,0,0): 'i', (0,1,0,1,1,0): 'j',
    (1,0,1,0,0,0): 'k', (1,1,1,0,0,0): 'l', (1,0,1,1,0,0): 'm', (1,0,1,1,1,0): 'n', (1,0,1,0,1,0): 'o',
    (1,1,1,1,0,0): 'p', (1,1,1,1,1,0): 'q', (1,1,1,0,1,0): 'r', (0,1,1,1,0,0): 's', (0,1,1,1,1,0): 't',
    (1,0,1,0,0,1): 'u', (1,1,1,0,0,1): 'v', (0,1,0,1,1,1): 'w', (1,0,1,1,0,1): 'x', (1,0,1,1,1,1): 'y',
    (1,0,1,0,1,1): 'z', (0,0,0,0,0,0): ' '
}


def decode_braille(dot_patterns):
    """
    Decode one line or one flat list of Braille tuples.
    """
    result = ''
    for pattern in dot_patterns:
        letter = braille_map.get(tuple(pattern), '?')
        result += letter
    return result


def decode_lines(all_patterns):
    """
    Decode multiple lines of Braille tuples.
    """
    decoded_lines = []
    for line_patterns in all_patterns:
        decoded_lines.append(decode_braille(line_patterns))
    return '\n'.join(decoded_lines)


def check_accuracy(decoded_text, filepath='English Output.txt'):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            expected = f.read().strip()
    except FileNotFoundError:
        print("English Output.txt not found. Skipping accuracy check.")
        return

    correct = 0
    total = min(len(decoded_text), len(expected))

    for i in range(total):
        if decoded_text[i] == expected[i]:
            correct += 1

    accuracy = (correct / len(expected)) * 100 if len(expected) > 0 else 0

    print("\n--- Accuracy Report ---")
    print(f"Expected length : {len(expected)} characters")
    print(f"Decoded length  : {len(decoded_text)} characters")
    print(f"Correct matches : {correct}")
    print(f"Accuracy        : {accuracy:.2f}%")