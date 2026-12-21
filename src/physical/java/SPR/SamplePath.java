package SPR;
import java.util.ArrayList;

import Common.Config;

public class SamplePath {
	private int K;
	private int y;
	private int[] n; // note that the index 0 is for sharing pool
	private int [] q; // note that the index 0 is for sharing pool
	private int[] f; // note that the index 0 is for sharing pool

	private int VNF_state; //we use the two's complement binary representation of VNF_state integer to represent the state of each VNF
										// e.g., 000001010 means the first and the third VNF is down while the others are working
										// note that we let the position of the first VNF at the second bit position in the right

	private double[] lambda; //note that here lambda[k] = k* Delta * 1/MTTF
	private double[] mu; //note that here mu[k] = k* Delta * 1/MTTR 

	private int process_flag; // process_flag=0 if failure, process_flag=1 if repair, process_flag=2 if nothing happened
	private int concerned_k;
		
	private int waitting_list_manner;
	
	private int total_failure;

	private double[] total_prob_aux;
		
	public SamplePath(ArrayList<Integer> input_n_list, int init_y, double[] input_lambda, 
			double[] input_mu, double[] input_mu_minus_lambda, int input_waitting_list_manner) {
		// if waitting_list_manner=1, then we select the first down VNF
		// if waitting_list_manner=2, then we select the last down VNF
		// if waitting_list_manner=3, then we select the down VNF randomly
		waitting_list_manner=input_waitting_list_manner;
	
		K=input_n_list.size();
		n=new int[K+1];
		n[0]=0;
		int total_n=0;
		for (int k = 1; k <=K; k++) {
			n[k]=input_n_list.get(k-1);
			total_n+=input_n_list.get(k-1);
		}
		
		q=new int[K+1];
		f=new int[K+1];
		y=init_y;
		
		
		lambda=input_lambda;
		mu=input_mu;
		
		double constant_prob_failure=(total_n+y)*lambda[1];
		
		total_prob_aux=new double[input_mu_minus_lambda.length];
		for (int i = 0; i < input_mu_minus_lambda.length; i++) {
			total_prob_aux[i]=constant_prob_failure+input_mu_minus_lambda[i];
		}
	}
	
	private void initialization() {
		q[0]=y;
		f[0]=0;
		for (int k = 1; k <=K; k++) {
			q[k]=0;
			f[k]=0;
		}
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
			if (concerned_k>0) {
				// it is VNF_k
				if(q[0]>f[0]) {
					// VNF_K borrows a backup VM from sharing pool, its state will not change in this case
					q[concerned_k]++;
					q[0]--;
				}
				else {
					// check whether VNF_k need to update its state from working to down
					if ((VNF_state&(1<<concerned_k))==0) {
						// VNF_k is working before this failure
						if (q[concerned_k]<f[concerned_k]) {
							// VNF_k goes to down, i.e., from 0 to 1
							VNF_state|=(1<<concerned_k);
						}
					}				
				}
			}
		}//end failure process
		else if (process_flag==1) {
			// repair process
			f[concerned_k]--;
			total_failure--;
			if (concerned_k>0) {
				// it is VNF_k
				if ((VNF_state&(1<<concerned_k))==0) {
					// VNF_k is working before this repair,
					// so, VNF_k releases a shared backup
					q[concerned_k]--;
					if (VNF_state!=0) {
						// there is VNF that is down
						assignReleasedBackup();
					}
					else {
						q[0]++;
					}
				}
				else if (q[concerned_k]==f[concerned_k]) {
					// before this repair, q is less than f, so we need to update the state of this VNF
					VNF_state&=~(1<<concerned_k);
				}		
			}
			else {
				// it is sharing pool
				if (VNF_state!=0) {
					// there is VNF that is down
					assignReleasedBackup();
					q[0]--;
				}
			}
		}//end repair process
	
	}
	
	private void assignReleasedBackup() {
		int target_k=0;
		if (waitting_list_manner==1) {
			target_k=Integer.numberOfTrailingZeros(Integer.lowestOneBit(VNF_state));
		}
		else if (waitting_list_manner==2) {
			target_k=Integer.numberOfTrailingZeros(Integer.highestOneBit(VNF_state));
		}
		else if (waitting_list_manner==3) {
			//random selection
			int ind=Config.rand.nextInt(Integer.bitCount(VNF_state));
			int tmp=VNF_state;
			while (ind > 0) {
		        // Unset the lowest set bit in tmp
		        tmp &= tmp - 1;
		        ind--;
		    }
			target_k=Integer.numberOfTrailingZeros(tmp);
		}
		else{
			System.err.println("Error: waitting_list_manner is not in {1,2,3}!"); 	
		}
		
		q[target_k]++;				
		
		if (q[target_k]==f[target_k]) {
			VNF_state&=~(1<<target_k);
		}				
	}
	
	private void identifEvent() {
		double xi=Config.rand.nextDouble();
		
		double total_prob=total_prob_aux[total_failure];
		
		if (total_prob>1.0) {
			System.err.println("Error: total_prob >1, total_prob="+Double.toString(total_prob));
		}
		if (xi<total_prob) {
			//either a failure or a repair event happens
			if (xi<lambda[q[0]-f[0]]) {
				// failure of a VM in sharing pool
				process_flag=0;
				concerned_k=0;
			}
			else {
				double accumulation=lambda[q[0]-f[0]]+mu[f[0]];
				if (xi<accumulation) {
					// repair of a VM in sharing pool
					process_flag=1;
					concerned_k=0;
				}
				else {
					// a for loop to check VNF
					for (int k = 1; k <K; k++) {
						accumulation+=lambda[n[k]+q[k]-f[k]];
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
					process_flag=(xi<accumulation+lambda[n[K]+q[K]-f[K]])?0:1;
					concerned_k=K;
				}
			}
		}// end if xi<total_prob
		else {
			// no change state
			process_flag=2;
		}
	
	}

	
	
}
