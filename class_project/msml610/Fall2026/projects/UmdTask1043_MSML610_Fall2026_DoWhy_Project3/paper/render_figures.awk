# Expand the commented TikZ blocks into a build copy of each chapter.
/^% ```tikz$/ {
    print "\\begin{figure}[H]"
    print "  \\centering"
    drawing = 1
    next
}
drawing && /^% ```$/ {
    drawing = 0
    next
}
drawing {
    sub(/^% ?/, "")
    print
    next
}
/^% caption=/ {
    sub(/^% caption=/, "")
    print "  \\caption{" $0 "}"
    next
}
/^% label=/ {
    sub(/^% label=/, "")
    print "  \\label{" $0 "}"
    print "\\end{figure}"
    next
}
{ print }
