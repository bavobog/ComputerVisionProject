{
  description = "Lean 4 + Mathlib for the drift proofs. `nix develop`, then `lake exe cache get && lake build`.";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          # elan reads lean-toolchain and fetches the matching Lean; Mathlib's cache needs curl and git
          packages = with pkgs; [ elan git curl ];
        };
      });
    };
}
