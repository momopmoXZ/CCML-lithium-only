import re

# Whitelist of terms that should trigger keeping the full name (or more than just the first word)
WHITELIST = {
    "La", "Laguna", "Mt.", "Mt", "Gib", "Mustang", "Nevada", "North", "East", 
    "South", "West", "Paradox", "Rincon", "Sal", "Salar", "Salinas", "San", "China", "Great", "Lithium"
}

def experimental_clean_name(name: str) -> str:
    """
    Experimental cleaning:
    - If the first word is in the WHITELIST, return the name as is (but cleaned of punctuation).
    - Otherwise, return only the first word.
    """
    if not isinstance(name, str) or not name.strip():
        return ""
    
    # Remove leading/trailing whitespace
    name = name.strip()
    
    # Handle cases like "Canmax (Suzhou TA&A Ultra Clean Technology Co., Ltd)"
    # We want to treat the part before the parenthesis as the name to check
    name_before_bracket = re.split(r"[\(\[]", name)[0].strip()
    
    # We split into words. 
    words = name_before_bracket.split()
    if not words:
        return ""
    
    # Extract first word and strip common punctuation to check against whitelist
    first_word_raw = words[0]
    first_word_clean = first_word_raw.strip(",.;:()[]{}")
    
    # Check whitelist
    if first_word_clean in WHITELIST or first_word_raw in WHITELIST:
        # Keep the whole name before bracket
        return name_before_bracket
    else:
        # Just return the first word
        return first_word_clean

def clean_ownership_experimental(ownership_str: str) -> str:
    """
    Extracts the primary owner (first one) and prepares it for cleaning.
    Example: "Argosy Minerals Ltd. (77.5%), Puna Mining (22.5%)" -> "Argosy Minerals Ltd."
    Then the caller (mapping_logic) will apply regular cleaning and experimental first-word logic.
    """
    if not isinstance(ownership_str, str) or not ownership_str.strip():
        return ""
        
    # 1. Take the first owner (split by comma or semicolon)
    # Re-using the logic from the user request
    first_part = re.split(r"[,;]", ownership_str)[0].strip()
    
    # 2. Extract ONLY the company name part (remove brackets and percentages)
    # Matches "(...) ", "[...] ", "100%", etc.
    # We strip everything after the first open parenthesis, bracket, or percent symbol
    clean_name = re.split(r"[\(\[%]", first_part)[0].strip()
    
    return clean_name
