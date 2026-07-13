# Analysis

## Layer 4, Head 6

This attention head focuses on the token immediately preceding each position. For the [MASK] token, it consistently attends to the word that comes right before it, regardless of what part of speech that word is. This head helps BERT capture local context from the left side of each word, complementing the next-token attention heads that capture right-side context.

The pattern is extremely consistent: in every test sentence, the [MASK] token gave the highest attention weight to the word directly before it, with weights ranging from 0.571 to 0.979.

Example Sentences:
- "John said [MASK] was tired." The [MASK] attends to "said" (0.951), the preceding verb, to determine that a pronoun should fill the mask.
- "The book is [MASK] the table." The [MASK] attends to "is" (0.878), the preceding auxiliary verb, helping identify that a preposition is needed.

## Layer 4, Head 10

This attention head connects function words and modifiers to the head noun of the noun phrase that follows. When the [MASK] represents a determiner, preposition, or adjective, this head attends to the key noun that the [MASK] word relates to, often skipping over intervening articles like "the."

This is notably different from simple next-token attention because in sentences where the next token is "the", this head looks past it to reach the noun (e.g., attending to "table" rather than "the"). The attention weights for these connections range from 0.808 to 0.916.

Example Sentences:
- "The book is [MASK] the table." The [MASK] (a preposition) attends to "table" (0.876), the object of the prepositional phrase, bypassing the article "the."
- "I saw [MASK] dog in the yard." The [MASK] (a determiner) attends to "dog" (0.916), the noun it determines, to predict that a word like "the" or "a" should appear.

