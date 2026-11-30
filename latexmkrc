# Project default: pdfLaTeX; BibTeX is handled automatically by latexmk.
# 工程使用子目录：样式在 styles/，文献在 bib/，字体度量在 fonts/。
# latexmk 会读取本文件，因此本地编译、编辑器与 Overleaf 都无需额外配置。
$pdf_mode = 1;
$pdflatex = 'pdflatex -no-shell-escape %O %S';

use Config;
# Keep paths relative to the project even when the Windows path contains Chinese.
$bibtex_fudge = 0;
my $sep = $Config{path_sep};
my %dirs = (
    TEXINPUTS => [qw(. styles fonts)],
    BIBINPUTS => [qw(. bib)],
    BSTINPUTS => [qw(bib)],
    TFMFONTS  => [qw(fonts)],
    VFFONTS   => [qw(fonts)],
);
for my $var (keys %dirs) {
    $ENV{$var} = join($sep, (map { "./$_" } @{$dirs{$var}}), $ENV{$var} // '');
}
@default_files = ('main.tex');
