import java.io.*;
import java.math.BigInteger;
import java.nio.file.*;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Polynomial Constant Finder (No Interpolation)
 *
 * Problem (summarized):
 * - Input: JSON with n encoded (x, y) pairs where x is the key "1","2",... and y is given as:
 *      { "base": "<b>", "value": "<digits in base b>" }
 * - Also given: k = m + 1 where m is polynomial degree.
 * - Task: decode all points (x, y) to decimal, solve for coefficients of degree m polynomial
 *   y = a_m x^m + ... + a_1 x + c, then output constant term c.
 * - Constraint: Do NOT use interpolation formulae; solve by Gaussian elimination.
 *
 * Extra:
 * - If all points are not consistent, try all C(n, k) subsets, pick the polynomial that
 *   fits the most points exactly. If ties: prefer integer c, then smaller |c|.
 * - Export results to outputX.json files.
 */
public class Main {

    // ---------- Big Rational (exact) ----------
    static final class BigRat implements Comparable<BigRat> {
        final BigInteger num; // numerator
        final BigInteger den; // denominator (positive)
        BigRat(BigInteger n, BigInteger d) {
            if (d.signum() == 0) throw new ArithmeticException("Denominator zero");
            if (d.signum() < 0) { n = n.negate(); d = d.negate(); }
            BigInteger g = n.gcd(d);
            this.num = n.divide(g);
            this.den = d.divide(g);
        }
        BigRat(long n) { this(BigInteger.valueOf(n), BigInteger.ONE); }
        static BigRat of(BigInteger n) { return new BigRat(n, BigInteger.ONE); }
        BigRat add(BigRat o){ return new BigRat(num.multiply(o.den).add(o.num.multiply(den)), den.multiply(o.den)); }
        BigRat sub(BigRat o){ return new BigRat(num.multiply(o.den).subtract(o.num.multiply(den)), den.multiply(o.den)); }
        BigRat mul(BigRat o){ return new BigRat(num.multiply(o.num), den.multiply(o.den)); }
        BigRat div(BigRat o){ return new BigRat(num.multiply(o.den), den.multiply(o.num)); }
        BigRat neg(){ return new BigRat(num.negate(), den); }
        boolean isInteger(){ return den.equals(BigInteger.ONE); }
        public int compareTo(BigRat o){ return num.multiply(o.den).compareTo(o.num.multiply(den)); }
        BigRat abs(){ return new BigRat(num.abs(), den); }
        @Override public String toString(){
            return isInteger() ? num.toString() : (num.toString() + "/" + den.toString());
        }
    }

    // ---------- Base conversion (0-9a-z up to base 36; enough for the given tests) ----------
    static BigInteger parseInBase(String s, int base){
        s = s.toLowerCase(Locale.ROOT).trim();
        BigInteger B = BigInteger.valueOf(base);
        BigInteger acc = BigInteger.ZERO;
        for(char ch: s.toCharArray()){
            int v = Character.digit(ch, base);
            if (v < 0) throw new IllegalArgumentException("Bad digit '"+ch+"' for base "+base);
            acc = acc.multiply(B).add(BigInteger.valueOf(v));
        }
        return acc;
    }

    // ---------- JSON-lite parser tailored to the fixed format ----------
    static final Pattern ENTRY = Pattern.compile(
        "\"(\\d+)\"\\s*:\\s*\\{\\s*\"base\"\\s*:\\s*\"(\\d+)\"\\s*,\\s*\"value\"\\s*:\\s*\"([0-9a-zA-Z]+)\"\\s*\\}");

    static class TestCase {
        int n, k;
        List<Integer> xs = new ArrayList<>();
        List<BigInteger> ys = new ArrayList<>();
    }

    static TestCase parseCase(String json){
        TestCase tc = new TestCase();
        Matcher nk = Pattern.compile("\"n\"\\s*:\\s*(\\d+).*?\"k\"\\s*:\\s*(\\d+)", Pattern.DOTALL).matcher(json);
        if (!nk.find()) throw new IllegalArgumentException("Cannot find n,k");
        tc.n = Integer.parseInt(nk.group(1));
        tc.k = Integer.parseInt(nk.group(2));

        Matcher m = ENTRY.matcher(json);
        while(m.find()){
            int x = Integer.parseInt(m.group(1));
            int base = Integer.parseInt(m.group(2));
            String val = m.group(3);
            BigInteger y = parseInBase(val, base);
            tc.xs.add(x);
            tc.ys.add(y);
        }
        if (tc.xs.size() != tc.n) {
            // allow unordered or extra—but keep what we found
            // (the inputs provided are well-formed)
        }
        // sort by x
        List<Integer> order = new ArrayList<>();
        for(int i=0;i<tc.xs.size();i++) order.add(i);
        order.sort(Comparator.comparingInt(i -> tc.xs.get(i)));
        List<Integer> xs2 = new ArrayList<>();
        List<BigInteger> ys2 = new ArrayList<>();
        for(int i: order){ xs2.add(tc.xs.get(i)); ys2.add(tc.ys.get(i)); }
        tc.xs = xs2; tc.ys = ys2;
        return tc;
    }

    // ---------- Build Vandermonde row (highest power first) ----------
    static BigRat[] vanderRow(int x, int deg){
        BigRat[] row = new BigRat[deg+1];
        BigInteger bx = BigInteger.valueOf(x);
        BigInteger pow = BigInteger.ONE;
        // we need x^deg, ..., x^0
        BigInteger[] pows = new BigInteger[deg+1];
        pows[deg] = BigInteger.ONE; // x^0
        for (int p=1; p<=deg; p++) {
            pows[deg - p] = pows[deg - p + 1].multiply(bx); // fill backwards
        }
        for (int i=0;i<=deg;i++){
            row[i] = BigRat.of(pows[i]);
        }
        return row;
    }

    // ---------- Gaussian elimination on rationals ----------
    static BigRat[] solveLinear(BigRat[][] A, BigRat[] b){
        int n = b.length;
        // Augment
        BigRat[][] M = new BigRat[n][n+1];
        for(int i=0;i<n;i++){
            System.arraycopy(A[i], 0, M[i], 0, n);
            M[i][n] = b[i];
        }
        // forward
        for(int col=0; col<n; col++){
            int pivot = col;
            while(pivot<n && M[pivot][col].num.equals(BigInteger.ZERO)) pivot++;
            if (pivot==n) throw new ArithmeticException("Singular matrix");
            if (pivot!=col){
                BigRat[] tmp = M[col]; M[col]=M[pivot]; M[pivot]=tmp;
            }
            BigRat piv = M[col][col];
            // normalize
            for(int j=col; j<=n; j++) M[col][j] = M[col][j].div(piv);
            // eliminate below
            for(int r=col+1; r<n; r++){
                BigRat f = M[r][col];
                if (f.num.equals(BigInteger.ZERO)) continue;
                for(int j=col; j<=n; j++){
                    M[r][j] = M[r][j].sub(f.mul(M[col][j]));
                }
            }
        }
        // back-substitute
        BigRat[] x = new BigRat[n];
        for(int i=n-1;i>=0;i--){
            BigRat acc = M[i][n];
            for(int j=i+1;j<n;j++) acc = acc.sub(M[i][j].mul(x[j]));
            x[i] = acc; // M[i][i] is 1
        }
        return x;
    }

    // evaluate polynomial (coeffs: a_m ... a_0), x integer → exact rational
    static BigRat eval(BigRat[] coeffs, int x){
        BigRat s = new BigRat(0);
        BigRat bx = BigRat.of(BigInteger.valueOf(x));
        for (int i=0;i<coeffs.length;i++){
            s = s.mul(bx).add(coeffs[i]);
        }
        return s;
    }

    // choose best polynomial among all size-k subsets
    static class FitResult {
        BigRat[] coeffs;
        int matched;
        List<Integer> unmatchedIdx; // 1-based indices of points not matching
    }

    static FitResult bestFit(List<Integer> xs, List<BigInteger> ys, int k){
        int n = xs.size();
        int deg = k - 1;
        FitResult best = null;

        int[] idx = new int[n];
        for (int i=0;i<n;i++) idx[i]=i;

        // generate all k-combinations (n<=10 → fine)
        int[] comb = initFirstComb(k);
        while (comb != null){
            // build system for this subset
            BigRat[][] A = new BigRat[k][k];
            BigRat[] b = new BigRat[k];
            for(int row=0; row<k; row++){
                int i = comb[row];
                A[row] = vanderRow(xs.get(i), deg);
                b[row] = BigRat.of(ys.get(i));
            }
            BigRat[] coeffs;
            try {
                coeffs = solveLinear(A, b); // [a_m ... a_0]
            } catch (ArithmeticException ex){
                comb = nextComb(comb, n, k);
                continue; // singular; skip
            }

            // count matches
            List<Integer> unmatched = new ArrayList<>();
            int hits = 0;
            for(int i=0;i<n;i++){
                BigRat val = eval(coeffs, xs.get(i));
                BigRat target = BigRat.of(ys.get(i));
                if (val.num.equals(target.num) && val.den.equals(target.den)) {
                    hits++;
                } else {
                    unmatched.add(i+1); // 1-based index for reporting
                }
            }

            if (best == null || hits > best.matched
                    || (hits == best.matched && betterTieBreak(coeffs, best.coeffs))) {
                best = new FitResult();
                best.coeffs = coeffs;
                best.matched = hits;
                best.unmatchedIdx = unmatched;
            }

            comb = nextComb(comb, n, k);
        }
        return best;
    }

    // prefer integer c, then smaller |c|
    static boolean betterTieBreak(BigRat[] a, BigRat[] b){
        BigRat ca = a[a.length-1];
        BigRat cb = b[b.length-1];
        if (ca.isInteger() && !cb.isInteger()) return true;
        if (!ca.isInteger() && cb.isInteger()) return false;
        return ca.abs().compareTo(cb.abs()) < 0;
    }

    // combinations helpers
    static int[] initFirstComb(int k){
        int[] c = new int[k];
        for (int i=0;i<k;i++) c[i]=i;
        return c;
    }
    static int[] nextComb(int[] c, int n, int k){
        int i = k - 1;
        while (i >= 0 && c[i] == n - k + i) i--;
        if (i < 0) return null;
        c[i]++;
        for (int j=i+1;j<k;j++) c[j] = c[j-1] + 1;
        return c;
    }

    // write result JSON file
    static void writeResult(String filename, FitResult fr){
        try {
            StringBuilder sb = new StringBuilder();
            sb.append("{\n");
            sb.append("  \"constant_c\": \"").append(fr.coeffs[fr.coeffs.length-1]).append("\",\n");
            sb.append("  \"matched_points\": ").append(fr.matched).append(",\n");
            sb.append("  \"unmatched_indices\": ").append(fr.unmatchedIdx.toString()).append("\n");
            sb.append("}\n");
            Files.write(Paths.get(filename), sb.toString().getBytes());
            System.out.println("Saved -> " + filename);
        } catch (IOException e) { e.printStackTrace(); }
    }

    public static void main(String[] args) {
        // --------- your two testcases as strings ---------
        String json1 = "{\n" +
            "    \"keys\": { \"n\": 4, \"k\": 3 },\n" +
            "    \"1\": { \"base\": \"10\", \"value\": \"4\" },\n" +
            "    \"2\": { \"base\": \"2\", \"value\": \"111\" },\n" +
            "    \"3\": { \"base\": \"10\", \"value\": \"12\" },\n" +
            "    \"6\": { \"base\": \"4\", \"value\": \"213\" }\n" +
            "}\n";

        String json2 = "{\n" +
            "\"keys\": {\"n\": 10, \"k\": 7},\n" +
            "\"1\": {\"base\": \"6\", \"value\": \"13444211440455345511\"},\n" +
            "\"2\": {\"base\": \"15\", \"value\": \"aed7015a346d635\"},\n" +
            "\"3\": {\"base\": \"15\", \"value\": \"6aeeb69631c227c\"},\n" +
            "\"4\": {\"base\": \"16\", \"value\": \"e1b5e05623d881f\"},\n" +
            "\"5\": {\"base\": \"8\", \"value\": \"316034514573652620673\"},\n" +
            "\"6\": {\"base\": \"3\", \"value\": \"2122212201122002221120200210011020220200\"},\n" +
            "\"7\": {\"base\": \"3\", \"value\": \"20120221122211000100210021102001201112121\"},\n" +
            "\"8\": {\"base\": \"6\", \"value\": \"20220554335330240002224253\"},\n" +
            "\"9\": {\"base\": \"12\", \"value\": \"45153788322a1255483\"},\n" +
            "\"10\": {\"base\": \"7\", \"value\": \"1101613130313526312514143\"}\n" +
            "}\n";

        // --------- parse, solve, print, export ---------
        runCase("Testcase 1", json1, "output1.json");
        runCase("Testcase 2", json2, "output2.json");
    }

    static void runCase(String label, String json, String outFile){
        System.out.println("=== " + label + " ===");
        TestCase tc = parseCase(json);
        int deg = tc.k - 1;
        FitResult res = bestFit(tc.xs, tc.ys, tc.k);

        BigRat c = res.coeffs[res.coeffs.length - 1];
        System.out.println("Degree m = " + deg);
        System.out.println("Constant c = " + c);
        System.out.println("Matches = " + res.matched + " / " + tc.n);
        if (!res.unmatchedIdx.isEmpty()){
            System.out.println("Unmatched point indices (1-based): " + res.unmatchedIdx);
        }

        // export JSON result beside your code
        writeResult(outFile, res);
        System.out.println();
    }
}
