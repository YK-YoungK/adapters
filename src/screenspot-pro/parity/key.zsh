# Source from an interactive zsh terminal: source ./key.zsh
printf 'ScreenSpot-Pro 2077 API key (hidden): '
if IFS= read -rs PARITY_API_KEY; then
  printf '\n'
  if [[ -n "$PARITY_API_KEY" ]]; then
    export PARITY_API_KEY
  else
    printf 'No key was entered. Source this file again.\n' >&2
  fi
else
  printf '\nKey entry was interrupted.\n' >&2
fi
