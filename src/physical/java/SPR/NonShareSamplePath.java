package SPR;
import java.util.ArrayList;
import java.util.Arrays;

import Common.Config;

public class NonShareSamplePath {
	private int K;
	private int[] n; // note that the index 0 is the first index of VNF, also, n include q, since now the backup is exclusively used for each VNF
	private int [] q; // note that the index 0 is the first index of VNF
	private int[] f; // note that the index 0 is the first index of VNF
	
		
	private int VNF_state; //we use the two's complement binary representation of VNF_state integer to represent the state of each VNF
										// e.g., 000001010 means the second and the fourth VNF is down while the others are working
										// note that we let the position of the first VNF at the first bit position in the right
	
	private double[] lambda; //note that here lambda[k] = k* Delta * 1/MTTF
	private double[] mu; //note that here mu[k] = k* Delta * 1/MTTR 
	private double[] total_prob_aux;
	
	private int process_flag; // process_flag=0 if failure, process_flag=1 if repair, process_flag=2 if nothing happened
	private int concerned_k;
			
	private int total_failure;
	
	public NonShareSamplePath(ArrayList<Integer> input_n_list, int init_y, double[] input_lambda, 
			double[] input_mu, double[] input_mu_minus_lambda) {
	
		K=input_n_list.size();
		n=new int[K];
		q=new int[K];
		f=new int[K];

		int total_n=0;
		for (int k =0 ; k <K; k++) {
			n[k]=(input_n_list.get(k)+init_y);
			q[k]=init_y;
			total_n+=n[k];
		}
		for (int k = 0; k <K; k++) {
			if (n[k]!=total_n/K) {
				System.err.println("Error: in nonsharing SPR sample path, the n[k] is not equal among k");
			}
		}
		
		
		lambda=input_lambda;
		mu=input_mu;
		
		double constant_prob_failure=total_n*lambda[1];
		total_prob_aux=new double[input_mu_minus_lambda.length];
		for (int i = 0; i < input_mu_minus_lambda.length; i++) {
			total_prob_aux[i]=constant_prob_failure+input_mu_minus_lambda[i];
		}
	}
	
	private void initialization() {
		Arrays.fill(f, 0);
		VNF_state=0;
		total_failure=0;
	}
	
	public int generate() {
		
		int downtime_count=0;
		initialization(); //initialize the q and f array
		for (int t = 0; t < Config.num_periods; t++) {
			statesTrans();
			//check whether any VNF is down
			if (VNF_state!=0) {
				downtime_count++;
			}			
		}
		return downtime_count;
	}
	
	private void statesTrans() {
		identifEvent();
		if (process_flag==0) {
			// failure process
			f[concerned_k]++;
			total_failure++;

			// check whether VNF_k need to update its state from working to down
			if ((VNF_state&(1<<concerned_k))==0) {
				// VNF_k is working before this failure
				if (q[concerned_k]<f[concerned_k]) {
					// VNF_k goes to down, i.e., from 0 to 1
					VNF_state|=(1<<concerned_k);
				}
			}				
		
		}//end failure process
		else if (process_flag==1) {
			// repair process
			f[concerned_k]--;
			total_failure--;
			if (q[concerned_k]==f[concerned_k]) {
				// before this repair, q is less than f, so we need to update the state of this VNF
				VNF_state&=~(1<<concerned_k);
			}
		}//end repair process
	
	}
	
	private void identifEvent() {
		double xi=Config.rand.nextDouble();
		
		double total_prob=total_prob_aux[total_failure];
		if (total_prob>1.0) {
			System.err.println("Error: total_prob >1, total_prob="+Double.toString(total_prob));
		}
		if (xi<total_prob) {
			//either a failure or a repair event happens
			// a for loop to check VNF
			double accumulation=0.0;
			int k=0;
			for (k = 0; k <K-1; k++) {
				accumulation+=lambda[n[k]-f[k]];
				if (xi<accumulation) {
					// failure of a VM in VNF_k
					process_flag=0;
					concerned_k=k;
					return;
				}
				else {
					accumulation+=mu[f[k]];
					if (xi<accumulation) {
						// repair of a VM in VNF_k
						process_flag=1;
						concerned_k=k;
						return;
					}
				}
			}
			process_flag=(xi<accumulation+lambda[n[k]-f[k]])?0:1;
			concerned_k=k;			
		}// end if xi<total_prob
		else {
			// no change state
			process_flag=2;
		}
	
	}

	
	
}

